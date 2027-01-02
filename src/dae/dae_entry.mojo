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
  ints      k array k's rank, 8 + 8 k .. its extents (k to 7); 72 to 76 the dtype words of y0, args, yp0, arrays 7 and 5 (of solve_dae 76 is reset's handle; of it
            and of a start 75 is dtype: 0 None, 1 'float32', 2 'float64'); 77 fun's
            handle, 78 events'; 79 the method; 80, 81 rtol's and atol's form, 82, 83 their lengths; 84 mass's form (DAE_NO_MASS, _PROGRAM,
            _MATRIX), 85 its handle, 86, 87 the matrix's length and columns; 88 first_step given; 89 dense_output (of a
            gradient dtype, as 75)
  floats    0 first_step, 1 max_step, 2 rtol, 3 atol, 4 t0 (of solve_dae reset_steps)

THE WORD (lane S10c, 2027-01-01) of a solve, of a start and (lane w1467) of their gradients is float32, or with dtype='float64' a float64 as its
64 bits (dae/system.mojo): y0, yp0, args, a given gradient, the mass matrix and the programs' numbers are in it, and so are the answers.

A start is made consistent before anything is integrated, on this library's device. Python-free; no state; each function of this
file once per call."""
from core.device_lent import LentAnswers
from core.device_write import on_device
from core.fn_f5_shared import (
    F5FloatPtr, F5IntPtr, f5_addr, f5_count, f5_field, f5_floats, f5_ints, f5_mint, f5_shape_text, f5_singles,
)
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_USER
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.result_array import result_notices_append
from core.result_store import ResultArray
from core.width_words import uge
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
from optimize.hybrid_call import resets_at_steps, resets_laid, resets_of, resets_scheduled
from optimize.hybrid_words import ResetsGiven
from optimize.ivp_body import ivp_record_words, ivp_saved_words
from optimize.ivp_lent import StepperGiven, StepperHeld
from optimize.program_work import program_work
from optimize.stepper_answer import (
    STEPPER_ROOM, STEPPER_STEPS, StepperPlan, stepper_answer, stepper_finite, stepper_first_step, stepper_one_rtol,
    stepper_operation, stepper_rtol_floor, stepper_span, stepper_tiny,
)
from optimize.stepper_call import (
    STEPPER_FLOAT64, StepperTime, stepper_attribute, stepper_bytes, stepper_checked, stepper_dtype, stepper_launch, stepper_limits,
    stepper_plan, stepper_times, stepper_tolerance, stepper_words, stepper_wrong,
)
from optimize.stepper_field import stepper_int
from optimize.words import (
    IN_STATE, IN_STEPS, IVP_FINISHED, IVP_FULL, IV_ARGS, IV_ASKS, IV_ASK_HEAD, IV_ASK_POINT, IV_ASK_ROOM, IV_COUNT, IV_DENSE, IV_EVENTS, IV_EVENT_SLOTS, IV_FUN, IV_FUN_SLOTS, IV_JAC,
    IV_JAC_FORM, IV_JAC_SLOTS, IV_LEN, IV_LIMITS, IV_METHOD, IV_N, IV_NARGS, IV_NE, IV_NT, IV_PAIR, IV_PB, IV_RECORD, IV_RESUME,
    IV_ROOM, IV_SIGNS, IV_STEPS, IV_TIMES, IV_WIDE, opt_range,
)
from pkpd.codes import PK_METHOD_BDF
from pkpd.width_steps import ofinite, oint, omax, oword
from usermodel.arith import word_int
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
comptime _I_WORD = 75  # lane S10c: dtype, of a solve and of a start, which are given no gradient (a gradient's: _I_GRADIENT_WORD)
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
comptime _I_GRADIENT_WORD = 89  # lane w1467: dtype, of a gradient, which has no dense_output
comptime _F_FIRST = 0
comptime _F_MAX = 1
comptime _F_RTOL = 2
comptime _F_ATOL = 3
comptime _F_T0 = 4
comptime _F_RESET_STEPS = 4  # lane S14a: of a solve, whose t0 is t_span's: reset_steps

#: The steps a solve is counted as for the host's tasks: its own number is not known before it ends.
comptime _EXPECTED_STEPS = 100
comptime _MOST_WORK = 1073741824


def _word_name[W: DType]() -> String:
    """Of an error's text."""
    return String("float64") if W == DType.uint64 else String("float32")


def _same(a: List[Int], b: List[Int]) -> Bool:
    if len(a) != len(b):
        return False
    for k in range(len(a)):  # small-loop(the axes)
        if a[k] != b[k]:
            return False
    return True


struct _Admitted[W: DType](Movable):
    """A call read and laid out, and the operations of its parts for a state (the host's task counts)."""

    var plan: StepperPlan[Self.W]
    var forward: Int
    var backward: Int
    var start: Int
    var lent: Bool

    def __init__(out self, var plan: StepperPlan[Self.W], forward: Int, backward: Int, start: Int, lent: Bool):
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


def _admit[W: DType, //](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, where: String, clock: StepperTime[W], method: Int, times: List[Scalar[W]],
                         stepwise: Bool, turns: Bool, mut notices: List[String], resets: ResetsGiven) raises -> _Admitted[W]:
    """What the four functions share: the starts, the tolerances, the programs, the mass matrix; and a solve's steps, events and resets, which
    a call without them leaves at their defaults. `turns`: the call is a gradient. W: the word of the call, in which y0, yp0 and args lie."""
    var shape = opt_shape(q, _A_Y0)
    if len(shape) != 1 and len(shape) != 2:
        raise Error("ValueError: " + where + ": y0 must be one state, (n,), or a batch of them, (B, n), got shape " + f5_shape_text(shape))
    var is_batch = len(shape) == 2
    var B = shape[0] if is_batch else 1
    var n = shape[len(shape) - 1]
    if B < 1 or n < 1:
        raise Error("ValueError: " + where + ": y0 is empty")
    var y0_there = on_device(q[unsafe_offset=_I_Y0])
    if not stepper_finite[W](a[unsafe_offset=_A_Y0], B * n, y0_there):
        raise Error("ValueError: All components of the initial state `y0` must be finite.")
    var yp0_there = False
    if a[unsafe_offset=_A_YP0] != 0:
        var slopes = opt_shape(q, _A_YP0)
        if not _same(slopes, shape):
            raise Error("ValueError: " + where + ": yp0 has the shape of y0, " + f5_shape_text(shape) + ", got " + f5_shape_text(slopes))
        yp0_there = on_device(q[unsafe_offset=_I_YP0])
        if not stepper_finite[W](a[unsafe_offset=_A_YP0], B * n, yp0_there):
            raise Error("ValueError: All components of the initial slope `yp0` must be finite.")
    var max_step = f[unsafe_offset=_F_MAX] if q[unsafe_offset=_I_METHOD] != 0 else Float64(1)  # (a start alone takes no step)
    if not (max_step > Float64(0)):
        raise Error("ValueError: `max_step` must be positive.")
    var tol = List[Scalar[W]](capacity=2 * n)
    stepper_tolerance(a[unsafe_offset=_A_RTOL], q[unsafe_offset=_I_RTOL], q[unsafe_offset=_I_RTOL_COUNT], f[unsafe_offset=_F_RTOL], n,
                      "ValueError: " + where + ": rtol must be a number or hold one for each of the " + String(n) + " components of y0", tol)
    stepper_rtol_floor(tol, n, notices)
    stepper_one_rtol(tol, n, String("BDF") if method == PK_METHOD_BDF else String("Radau"), where)
    stepper_tolerance(a[unsafe_offset=_A_ATOL], q[unsafe_offset=_I_ATOL], q[unsafe_offset=_I_ATOL_COUNT], f[unsafe_offset=_F_ATOL], n,
                      "ValueError: `atol` has wrong shape.", tol)
    for i in range(n, 2 * n):  # admission: atol
        if not uge(tol[i], oint[W](0)):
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
        if W != DType.float32:
            raise Error("ValueError: " + where + ": a program of this call calls functions of the library, which is run in float32: "
                        + "leave dtype to its default")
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
    var mass = List[Float32]()  # the program's plan
    var mass_numbers = List[Scalar[W]]()  # or the matrix's, a row an equation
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
            mass_numbers.append(oword[W](numbers[unsafe_offset=k]))
            if not ofinite(mass_numbers[k]):
                raise Error("ValueError: " + where + ": mass must hold finite " + _word_name[W]() +" numbers")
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
    var c = List[Scalar[W]]()
    c.append(oword[W](clock.t0))
    c.append(oword[W](1.0 if clock.tf >= clock.t0 else -1.0))
    c.append(clock.span)
    c.append(tol[0])
    c.append(omax(oword[W](max_step), stepper_tiny[W]()))
    c.append(first_step)
    p[IV_PB] = len(c)
    c.extend(tol^)
    # the scratch: M and two words, then each program's values and as many tangents or adjoints (dae/system.mojo)
    p[IV_FUN] = len(c)
    p[IV_FUN_SLOTS] = 2 * (um_plan_header(fun, UH_SLOTS) + mass_slots)
    p[IV_JAC_SLOTS] = dae_scratch_head(n)
    stepper_plan(c, fun, own_fun.wide)
    p[IV_JAC_FORM] = form
    p[IV_JAC] = len(c)
    stepper_plan(c, mass, own_mass.wide)
    c.extend(mass_numbers^)
    p[IV_EVENTS] = len(c)
    if gates > 0:
        p[IV_EVENT_SLOTS] = um_plan_header(events, UH_SLOTS)
    stepper_plan(c, events, own_events.wide)
    p[IV_ARGS] = len(c)
    p[IV_NARGS] = nargs
    var args_there = a[unsafe_offset=_A_ARGS] if args_lent else 0
    if nargs > 0 and args_there == 0:
        c.extend(Span(unsafe_ptr=stepper_words[W](a[unsafe_offset=_A_ARGS]), length=nargs))
    elif nargs > 0 and asked.on and turns:
        comptime if W == DType.float32:
            asked.lay_args(rebind[List[Float32]](c), args_there, nargs)  # (the asks' points hold args: copied there where the block lies)
    p[IV_TIMES] = len(c)
    c.extend(times.copy())
    p[IV_SIGNS] = len(c)
    for e in range(ne):  # small-loop(the events)
        c.append(oword[W](signs[e]))
    p[IV_LIMITS] = len(c)
    for e in range(ne):  # small-loop(the events)
        c.append(stepper_int[W](word_int(limits[e])))
    p[IV_WIDE] = 1 if W == DType.uint64 else 0
    p[IV_N] = n
    p[IV_NT] = len(times)
    p[IV_NE] = ne
    p[IV_METHOD] = method
    p[IV_RECORD] = 1 if stepwise else 0
    # one state's operations. A step: about three Newton iterations and, every fourth, the matrices (a tangent sweep a column) and their
    # inverse, 16 n^3; Radau's iteration has three evaluations, and its two matrices the orders n and 2 n
    var columns = 2 * n if implicit else n
    var matrices = columns * evaluation + 16 * n * n * n * (1 if method == PK_METHOD_BDF else 9)
    var iteration = (evaluation + 8 * n * n) * (1 if method == PK_METHOD_BDF else 5)
    p[IV_STEPS] = stepper_launch[W](STEPPER_STEPS, 3 * iteration + matrices)
    p[IV_ROOM] = (p[IV_STEPS] if B == 1 else STEPPER_ROOM) + ne
    p[IV_PAIR] = 1
    if resets.on:
        resets_laid(resets, p, c, clock, n, nargs, gates, dae_start_room(n, p[IV_FUN_SLOTS]), where)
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
        var replayed = StepperPlan[W](p^, c^, clock, B, is_batch, y0_there, 0, False)
        swap(replayed.asked, asked)
        replayed.lay()
        return _Admitted(replayed^, forward, backward, start, y0_there or yp0_there or args_there != 0)
    var plan = StepperPlan[W](p^, c^, clock, B, is_batch, y0_there, args_there, False)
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


struct _Pairs[W: DType](Movable):
    """The consistent starts of a call: a CPU library's in `home`, a GPU library's in rooms of the call's own device words."""

    var home: List[Scalar[Self.W]]
    var pair: Int
    var first: Int

    def __init__(out self, a: F5IntPtr, q: F5IntPtr, mut admitted: _Admitted[Self.W], mut rooms: LentAnswers, where: String) raises:
        comptime EACH = stepper_bytes[Self.W]()
        var words = admitted.plan.B * admitted.plan.n
        self.home = List[Scalar[Self.W]](unsafe_uninit_length=4 * words if MEMBER_ROUTE_COLUMN_HOST else 1)
        self.pair = Int(self.home.unsafe_ptr())
        self.first = self.pair + 2 * EACH * words
        var call = _start_of(a, q)
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            call.slope = self.pair + 3 * EACH * words
        else:
            self.pair = rooms.room(2 * words * (EACH // 4))  # (a room is counted in 32-bit words)
            self.first = rooms.room(words * (EACH // 4))
            admitted.plan.lend(0, 0)
        call.pair = self.pair
        call.first = self.first
        _started(dae_starts(admitted.plan.p, admitted.plan.c, call, admitted.plan.B, admitted.start, admitted.plan.asked), where)
        # from here on the integration begins from the pairs, which lie where this library made them
        admitted.plan.y0_there = not MEMBER_ROUTE_COLUMN_HOST


def _solve_times[W: DType, //](a: F5IntPtr, q: F5IntPtr, clock: StepperTime[W]) raises -> List[Scalar[W]]:
    if a[unsafe_offset=_A_EVAL] == 0:
        return List[Scalar[W]]()
    return stepper_times[W](f5_floats(a[unsafe_offset=_A_EVAL]), opt_shape(q, _A_EVAL), clock.t0, clock.tf)


def _noted(mut fields: List[ResultArray], notices: List[String]) raises:
    if len(notices) > 0:
        result_notices_append(fields, notices, List[Int](length=len(notices), fill=MEMBER_NOTICE_CATEGORY_USER))


struct _Given[W: DType](Movable):
    """A call's addresses with y0, yp0 and args in the word W where they lie (themselves where they came in it)."""

    var y0: StepperGiven[Self.W]
    var yp0: StepperGiven[Self.W]
    var args: StepperGiven[Self.W]
    var addresses: List[Int]

    def __init__(out self, a: F5IntPtr, q: F5IntPtr) raises:
        self.y0 = StepperGiven[Self.W](a[unsafe_offset=_A_Y0], f5_count(opt_shape(q, _A_Y0)), q[unsafe_offset=_I_Y0])
        self.yp0 = StepperGiven[Self.W](a[unsafe_offset=_A_YP0], f5_count(opt_shape(q, _A_YP0)) if a[unsafe_offset=_A_YP0] != 0 else 0,
                                        q[unsafe_offset=_I_YP0])
        self.args = StepperGiven[Self.W](a[unsafe_offset=_A_ARGS], f5_count(opt_shape(q, _A_ARGS)) if a[unsafe_offset=_A_ARGS] != 0 else 0,
                                         q[unsafe_offset=_I_ARGS])
        self.addresses = List[Int](capacity=DAE_FN_ADDRESSES)
        for k in range(DAE_FN_ADDRESSES):  # small-loop(the request's addresses)
            self.addresses.append(a[unsafe_offset=k])
        self.addresses[_A_Y0] = self.y0.address
        self.addresses[_A_YP0] = self.yp0.address
        self.addresses[_A_ARGS] = self.args.address


def _solve[W: DType](request: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    var where = String("mojolearn.dae.solve_dae")
    if request[unsafe_offset=_A_Y0] == 0 or request[unsafe_offset=_A_SPAN] == 0:
        raise Error("TypeError: " + where + ": t_span and y0 are required")
    var given = _Given[W](request, q)
    var a = f5_ints(Int(given.addresses.unsafe_ptr()))
    var clock = stepper_span[W](a[unsafe_offset=_A_SPAN], opt_shape(q, _A_SPAN), where)
    var times = _solve_times(a, q, clock)
    if q[unsafe_offset=_I_EVENTS] == 0 and (a[unsafe_offset=_A_TERMINAL] != 0 or a[unsafe_offset=_A_DIRECTION] != 0):
        raise Error("ValueError: " + where + ": terminal and direction describe events, and none are given")
    var steps = resets_at_steps(f[unsafe_offset=_F_RESET_STEPS], q[unsafe_offset=_I_RESET], where)
    var resets = resets_of(a, q, _A_EVENT_TIMES, q[unsafe_offset=_I_RESET], where)
    resets.steps = steps
    var dense = q[unsafe_offset=_I_DENSE] != 0
    if dense and len(opt_shape(q, _A_Y0)) != 1:
        raise Error("ValueError: " + where + ": dense_output takes one initial state, y0 of shape (n,)")
    var notices = List[String]()
    var admitted = _admit(a, q, f, where, clock, q[unsafe_offset=_I_METHOD], times, a[unsafe_offset=_A_EVAL] == 0, False, notices, resets)
    var held = StepperHeld[W](admitted.lent)
    var pairs = _Pairs[W](a, q, admitted, held.made, where)
    var fields = stepper_answer(admitted.plan, pairs.first, pairs.pair, a[unsafe_offset=_A_EVAL], dae_table_v1, dense, False, held)
    _ = len(pairs.home)  # (read through its address by the integration)
    _ = given^  # (as the call's arrays)
    _noted(fields, notices)
    f5_mint(fields^, result)


def _gradients[W: DType, //](admitted: _Admitted[W], y0_shape: List[Int], lent: Bool, mut there: LentAnswers,
                             mut fields: List[ResultArray]) raises -> List[Int]:
    """The three answers of a gradient, grad_y0, grad_yp0 and, with args, grad_args (a row a state of a batch): their addresses."""
    comptime EACH = stepper_bytes[W]()
    comptime DTYPE = stepper_dtype[W]()
    var count = f5_count(y0_shape)
    var k = admitted.plan.p[IV_NARGS]
    var args_shape = List[Int]()
    if admitted.plan.is_batch:
        args_shape.append(admitted.plan.B)
    args_shape.append(k)
    var at: List[Int] = [0, 0, 0]
    if lent:
        at[0] = there.make(String("grad_y0"), DTYPE, y0_shape, EACH * count, 0)
        at[1] = there.make(String("grad_yp0"), DTYPE, y0_shape, EACH * count, 0)
        if k > 0:
            at[2] = there.make(String("grad_args"), DTYPE, args_shape, EACH * admitted.plan.B * k, 0)
        return at^
    fields.append(f5_field("grad_y0", DTYPE, y0_shape, False))
    fields.append(f5_field("grad_yp0", DTYPE, y0_shape, False))
    if k > 0:
        fields.append(f5_field("grad_args", DTYPE, args_shape, False))
    for g in range(len(fields)):  # small-loop(the two or three answers)
        at[g] = f5_addr(fields[g])
    return at^


def _solve_vjp[W: DType](request: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """solve_dae_vjp: the solve again with its steps kept, a range of states at a time, then each range backward."""
    var where = String("mojolearn.dae.solve_dae_vjp")
    if request[unsafe_offset=_A_Y0] == 0 or request[unsafe_offset=_A_SPAN] == 0 or request[unsafe_offset=_A_GIVEN] == 0:
        raise Error("TypeError: " + where + ": t_span, y0 and grad_y are required")
    var starts = _Given[W](request, q)
    var bar = StepperGiven[W](request[unsafe_offset=_A_GIVEN], f5_count(opt_shape(q, _A_GIVEN)), q[unsafe_offset=_I_GIVEN])
    var a = f5_ints(Int(starts.addresses.unsafe_ptr()))
    var clock = stepper_span[W](a[unsafe_offset=_A_SPAN], opt_shape(q, _A_SPAN), where)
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
    var pairs = _Pairs[W](a, q, admitted, rooms, where)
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
    comptime SINGLES = StepperHeld[W].SINGLES  # the 32-bit words of a word
    var most = opt_range((words + row) * SINGLES + ints, B)
    var iw = List[Int32](length=most * ints, fill=Int32(0))
    var ws = List[Scalar[W]](unsafe_uninit_length=most * words if MEMBER_ROUTE_COLUMN_HOST else 1)
    var pull = DaePull(_start_of(a, q), pairs.pair, bar.address, given_there, at[0], at[1], at[2], lent)
    var stopped = 0
    var first = 0
    while first < B:  # driver-loop: over the ranges of a batch (one unless it is huge)
        var count = min(most, B - first)
        var held = StepperHeld[W](False)  # this range's device words
        var ws_at = Int(ws.unsafe_ptr())
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            held.open(count * words, count * ints, 1)
            ws_at = held.ws
            admitted.plan.lend(1 << 3 | 1 << 4, held.iw)
        var home = List[List[Scalar[W]]]()  # a CPU library's chunks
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
                home.append(List[Scalar[W]](unsafe_uninit_length=count * row))
                rows_at = Int(home[len(home) - 1].unsafe_ptr())
            else:
                rows_at = held.made.room(count * row * SINGLES)
            stepper_operation(dae_table_v1,  # (one test a chunk: the operation, or its rounds where the programs call the library)
                [pairs.pair + 2 * stepper_bytes[W]() * first * n, Int(admitted.plan.c.unsafe_ptr()), held.states, rows_at, ws_at, Int(iw.unsafe_ptr())],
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
    _ = starts^  # (read through their addresses until here)
    _ = bar^
    if stopped > 0:
        notices.append(where + ": " + String(stopped) + " states did not reach the end of t_span: their gradients are NaN")
    there.give_into(fields)
    _noted(fields, notices)
    f5_mint(fields^, result)
    _ = rooms^


def _clock_at[W: DType](t0: Float64, where: String) raises -> StepperTime[W]:
    if not ofinite(oword[W](t0)):
        raise Error("ValueError: " + where + ": t0 must be a finite " + _word_name[W]() +" number")
    return StepperTime[W](t0, t0)


def _start[W: DType](request: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """consistent_initial_conditions."""
    var where = String("mojolearn.dae.consistent_initial_conditions")
    if request[unsafe_offset=_A_Y0] == 0:
        raise Error("TypeError: " + where + ": y0 is required")
    var given = _Given[W](request, q)
    var a = f5_ints(Int(given.addresses.unsafe_ptr()))
    var notices = List[String]()
    var admitted = _admit(a, q, f, where, _clock_at[W](f[unsafe_offset=_F_T0], where), PK_METHOD_BDF, List[Scalar[W]](), False, False, notices,
                          ResetsGiven())
    var shape = opt_shape(q, _A_Y0)
    var call = _start_of(a, q)
    var lent = admitted.lent
    call.end = DAE_ANSWERS if lent else DAE_HOME
    var fields = List[ResultArray]()
    var there = LentAnswers(lent)
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        admitted.plan.lend(0, 0)
    if lent:
        call.first = there.make(String("y"), stepper_dtype[W](), shape, stepper_bytes[W]() * f5_count(shape), 0)
        call.slope = there.make(String("yp"), stepper_dtype[W](), shape, stepper_bytes[W]() * f5_count(shape), 0)
    else:
        fields.append(f5_field("y", stepper_dtype[W](), shape, False))
        fields.append(f5_field("yp", stepper_dtype[W](), shape, False))
        call.first = f5_addr(fields[0])
        call.slope = f5_addr(fields[1])
    _started(dae_starts(admitted.plan.p, admitted.plan.c, call, admitted.plan.B, admitted.start, admitted.plan.asked), where)
    _ = given^  # (read through its addresses until here)
    there.give_into(fields)
    _noted(fields, notices)
    f5_mint(fields^, result)


def _start_vjp[W: DType](request: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """consistent_initial_conditions_vjp."""
    var where = String("mojolearn.dae.consistent_initial_conditions_vjp")
    if request[unsafe_offset=_A_Y0] == 0:
        raise Error("TypeError: " + where + ": y0 is required")
    if request[unsafe_offset=_A_GIVEN] == 0 or request[unsafe_offset=_A_GIVEN_YP] == 0:
        raise Error("TypeError: " + where + ": grad_y and grad_yp are required")
    var starts = _Given[W](request, q)
    var bar = StepperGiven[W](request[unsafe_offset=_A_GIVEN], f5_count(opt_shape(q, _A_GIVEN)), q[unsafe_offset=_I_GIVEN])
    var bar_yp = StepperGiven[W](request[unsafe_offset=_A_GIVEN_YP], f5_count(opt_shape(q, _A_GIVEN_YP)), q[unsafe_offset=_I_GIVEN_YP])
    var a = f5_ints(Int(starts.addresses.unsafe_ptr()))
    var notices = List[String]()
    var admitted = _admit(a, q, f, where, _clock_at[W](f[unsafe_offset=_F_T0], where), PK_METHOD_BDF, List[Scalar[W]](), False, True, notices,
                          ResetsGiven())
    var shape = opt_shape(q, _A_Y0)
    var call = _start_of(a, q)
    var given = opt_shape(q, _A_GIVEN)
    var given_yp = opt_shape(q, _A_GIVEN_YP)
    if not _same(given, shape) or not _same(given_yp, shape):
        raise Error("ValueError: " + where + ": grad_y and grad_yp have the shape of y0, " + f5_shape_text(shape) + ", got "
                    + f5_shape_text(given) + " and " + f5_shape_text(given_yp))
    call.given_y = bar.address
    call.given_y_there = on_device(q[unsafe_offset=_I_GIVEN])
    call.given_yp = bar_yp.address
    call.given_yp_there = on_device(q[unsafe_offset=_I_GIVEN_YP])
    var lent = admitted.lent or call.given_y_there or call.given_yp_there
    call.end = DAE_ANSWERS if lent else DAE_HOME
    var fields = List[ResultArray]()
    var there = LentAnswers(lent)
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        admitted.plan.lend(0, 0)
    var at = _gradients(admitted, shape, lent, there, fields)
    call.first = at[0]
    call.slope = at[1]
    call.args_bar = at[2]
    _started(dae_turns(admitted.plan.p, admitted.plan.c, call, admitted.plan.B, 2 * admitted.start, admitted.plan.asked), where)
    _ = starts^  # (read through their addresses until here)
    _ = bar^
    _ = bar_yp^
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
        # (which word, one test a call; a gradient says it in another int, for that one is its array 7's dtype)
        if operation == DAE_FN_SOLVE:
            if q[unsafe_offset=_I_WORD] == STEPPER_FLOAT64:
                _solve[DType.uint64](a, q, f, result)
            else:
                _solve[DType.float32](a, q, f, result)
        elif operation == DAE_FN_SOLVE_VJP:
            if q[unsafe_offset=_I_GRADIENT_WORD] == STEPPER_FLOAT64:
                _solve_vjp[DType.uint64](a, q, f, result)
            else:
                _solve_vjp[DType.float32](a, q, f, result)
        elif operation == DAE_FN_START:
            if q[unsafe_offset=_I_WORD] == STEPPER_FLOAT64:
                _start[DType.uint64](a, q, f, result)
            else:
                _start[DType.float32](a, q, f, result)
        elif operation == DAE_FN_START_VJP:
            if q[unsafe_offset=_I_GRADIENT_WORD] == STEPPER_FLOAT64:
                _start_vjp[DType.uint64](a, q, f, result)
            else:
                _start_vjp[DType.float32](a, q, f, result)
        else:
            raise Error("RuntimeError: mojolearn dae entry: unknown operation " + String(operation))
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
