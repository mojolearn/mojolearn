# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""mojolearn.dde behind the C interface: the table "mojolearn.dde.functions.v1" (core/schema/functions/dde.json).

  1 solve_dde        the solution of y'(t) = f(t, y(t), y(t - tau_1), .., y(t - tau_k), args) from a history
  2 solve_dde_vjp    the gradient, in y0, args and history_args, of a number whose gradient in solve_dde's y is given

f, history, the events and, where they are no constants, the delays are UserObjectives over saved mojolearn.ops programs, admitted as
solve_ivp's fun is (optimize/stepper_call.mojo); no Python function is called. The keywords are solve_ivp's where they apply.

THE REQUEST (DDE_FN_ADDRESSES, _INTS, _FLOATS):
  addresses 0 y0, 3 args, 4 history_args (float32 or float64), 1 t_span, 2 t_eval, 5 terminal, 6 direction (float64), 7 the given
            gradient (float32 or float64; of solve_dde event_times, float64); 8 the delays, 9 rtol, 10 atol where they are arrays (float64)
  ints      k array k's rank, 8 + 8 k .. its extents, 72 + k its dtype word (of solve_dde 79 is reset's handle); 80, 81, 84 the handles of f, history and the events;
            82 the delays' form (DELAYS_*), 83 their handle, 91 their array's length; 85 the method (PK_METHOD_*); 86 first_step given;
            87, 88 rtol's and atol's forms (0 a number, 1 an array), 89, 90 their arrays' lengths; 92 the dtype (0 None, 1 'float32',
            2 'float64')
  floats    0 first_step, 1 max_step, 2 rtol, 3 atol, 4 the one delay given as a number

IN FLOAT64 (dtype; lane S10b, the gradient lane w1464): the same words and the same steps (dde/solve_body.mojo), and the same steps backward
(dde/pull_body.mojo), over the word W of 64 bits, the programs' numbers as they were written, the breakpoints and the delayed times to
float64's resolution. y0, args, history_args and grad_y in the other width are converted once where they lie. A program that calls the library
is float32's.

A BATCH: y0, args or history_args with a row a trajectory; one device thread or host turn a trajectory, each with its own steps and its own
history buffer.

ON THE DEVICE every step runs there (dde/run_device.mojo); of a call that was lent an array y stays there. t, the events and the counts
are host numbers in every call. Python-free; no state; each function of this file once per call."""
from std.builtin.sort import sort
from std.math import ceil
from checks.numerics import _nd_inf, _nd_nan
from core.device_write import on_device
from core.fn_f5_shared import (
    F5FloatPtr, F5IntPtr, f5_addr, f5_count, f5_field, f5_flags, f5_floats, f5_ints, f5_mint, f5_shape_text, f5_text_field, f5_words32,
)
from core.host_parallel import host_parallelize
from core.member_dtypes import MEMBER_F64, MEMBER_I32, MEMBER_U8
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_USER
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.result_array import ResultNesting, result_notices_append
from core.result_store import ResultArray
from core.rk_tableau import dop853_words, rk23_words
from core.width_words import uge, ult, unan, upos_inf
from dde.call import DdeArray, DdeCall, DdeCallOf
from dde.run_device import dde_run_device
from dde.run_host import dde_run_host, dde_run_host_asked
from dde.words import (
    DP_ASKS, DP_ASK_D, DP_ASK_ROOM, DD_CROWDED, DD_NOT_FINITE, DP_GATES, DP_HIT, DP_RESET, DP_RESETS, DP_RESET_SLOTS, DP_SEEN_MOST, DP_TIMED_ROWS,
    DC_FIRST_STEP, DC_GAP, DC_HEAD, DC_MAX_STEP, DC_REACH, DC_SPAN, DC_T0, DD_DONE, DD_ENDED, DD_LAUNCH, DD_MOST_WORDS, DD_TOO_LONG,
    DD_VANISHED, DP_ARGS_EACH, DP_BREAKS, DP_BY_PROGRAM, DP_COUNT, DP_EVENTS, DP_EVENT_SLOTS, DP_F, DP_F_SLOTS, DP_HIST,
    DP_GIVEN, DP_HIST_EACH, DP_HIST_SLOTS, DP_HITS_ROOM, DP_JUMP, DP_KEEP, DP_LAGS, DP_LAUNCH, DP_LEN, DP_LIMITS, DP_METHOD, DP_N, DP_NARGS,
    DP_NBREAKS, DP_NE, DP_NHIST, DP_NT, DP_ORDER, DP_PB, DP_PULL, DP_ROOM, DP_SIGNS, DP_TAU, DP_TAU_SLOTS, DP_TIMES, DP_WORDS, DP_Y0_EACH,
    dd_layout,
)
from optimize.asked_programs import AskedProgram, GivenProgram, asked_plan  # lane w1253: programs that call the library
from optimize.asked_step_cells import STEP_ASK_DELAYS, STEP_ASK_EVENTS, STEP_ASK_FUN, STEP_ASK_HISTORY
from optimize.asked_stepper import AskedSteps
from optimize.fn_shared import opt_objective_plan, opt_shape
from optimize.hybrid_call import resets_dues, resets_of, resets_rows, resets_scheduled
from optimize.hybrid_words import HYBRID_CROWDED_TEXT, HYBRID_NOT_FINITE_TEXT, ResetsGiven
from optimize.ivp_lent import StepperGiven
from optimize.program_work import program_work
from optimize.stepper_answer import stepper_finite, stepper_first_step, stepper_rtol_floor, stepper_span, stepper_tiny
from optimize.stepper_call import (
    STEPPER_FLOAT64, StepperTime, stepper_attribute, stepper_bytes, stepper_checked, stepper_dtype, stepper_launch, stepper_limits,
    stepper_plan, stepper_times, stepper_tolerance, stepper_words, stepper_wrong,
)
from optimize.stepper_field import stepper_int
from pkpd.codes import PK_METHOD_DOP853, PK_METHOD_RK23
from pkpd.ode_bodies import PK_ODE_TOO_SMALL, ode_rk_rows
from pkpd.width_steps import omax, onumber, oword
from usermodel.arith import word_int
from usermodel.lower import um_plan_header
from usermodel.words import UH_D, UH_NIN, UH_OUTN, UH_SLOTS, uh_in_size

comptime DDE_FN_ABI = "mojolearn.dde.functions.v1"
comptime DDE_FN_SOLVE = 1
comptime DDE_FN_VJP = 2
comptime DDE_FN_OPERATION_COUNT = 3  # one past the highest code
comptime DDE_FN_OPERATIONS = "1 solve_dde -;2 solve_dde_vjp -"
comptime DDE_FN_ADDRESSES = 11
comptime DDE_FN_INTS = 93
comptime DDE_FN_FLOATS = 5

comptime _A_Y0 = 0
comptime _A_SPAN = 1
comptime _A_EVAL = 2
comptime _A_ARGS = 3
comptime _A_HIST_ARGS = 4
comptime _A_TERMINAL = 5
comptime _A_DIRECTION = 6
comptime _A_GIVEN = 7
comptime _A_EVENT_TIMES = 7  # lane S5a: of a solve, which is given no gradient: event_times (float64, on the host), and reset's UserObjective where
comptime _I_RESET = 79       # a gradient's request has the dtype word of its array 7
comptime _A_DELAYS = 8
comptime _A_RTOL = 9
comptime _A_ATOL = 10
comptime _I_DTYPE = 72
comptime _I_F = 80
comptime _I_HISTORY = 81
comptime _I_DELAYS = 82
comptime _I_DELAYS_HANDLE = 83
comptime _I_EVENTS = 84
comptime _I_METHOD = 85
comptime _I_FIRST_GIVEN = 86
comptime _I_RTOL = 87
comptime _I_ATOL = 88
comptime _I_RTOL_COUNT = 89
comptime _I_ATOL_COUNT = 90
comptime _I_DELAYS_COUNT = 91
comptime _I_WORD = 92
comptime _F_FIRST = 0
comptime _F_MAX = 1
comptime _F_RTOL = 2
comptime _F_ATOL = 3
comptime _F_DELAY = 4

#: the delays' forms, as the schema writes them
comptime DELAYS_NONE = 0
comptime DELAYS_NUMBER = 1
comptime DELAYS_ARRAY = 2
comptime DELAYS_PROGRAM = 3

#: the most breakpoints of constant delays that are stepped to; whole orders are left to the error control past it
comptime _MOST_BREAKS = 65536
comptime _MOST_TRAJECTORIES = 2147483647


def _gap[W: DType]() -> Float64:
    """Eight spacings of the word at the interval's end: two times nearer than this part of it are one."""
    return 1.7763568394002505e-15 if W == DType.uint64 else 9.5367431640625e-07


def _history_program(mut asked: AskedSteps, mut given: GivenProgram, nhist: Int, where: String) raises -> List[Float32]:
    """The history's plan, a program of (t, history_args): t is the first word of its scratch, history_args' numbers those after it.
    Where the call's programs are replayed (lane w1253) the header that stands in its place, after the same checks."""
    if given.handle == 0:
        raise Error("TypeError: " + where + ": give history, a mojolearn.optimize.UserObjective over a saved mojolearn.ops program "
                    + "of t that answers the state before t0")
    if asked.on:
        var program = AskedProgram(given.handle, "history", where)
        if program.inputs[0] != 1:
            raise Error("ValueError: " + where + ": the program of history takes t (one value) as its first input and history_args as the others")
        if program.words() - 1 != nhist:
            raise Error("ValueError: " + where + ": history_args holds " + String(nhist) + " numbers; the program of history takes "
                        + String(program.words() - 1) + " after t")
        asked.paths[STEP_ASK_HISTORY] = program.path.copy()
        asked.outputs[STEP_ASK_HISTORY] = program.outputs
        asked.points[STEP_ASK_HISTORY] = 1 + nhist
        return asked_plan(1 + nhist, program.outputs)
    var plan = given.take(where, stepper_wrong("history"))
    if um_plan_header(plan, UH_NIN) < 1 or um_plan_header(plan, uh_in_size(0)) != 1:
        raise Error("ValueError: " + where + ": the program of history takes t (one value) as its first input and history_args as the others")
    var rest = um_plan_header(plan, UH_D) - 1
    if rest != nhist:
        raise Error("ValueError: " + where + ": history_args holds " + String(nhist) + " numbers; the program of history takes "
                    + String(rest) + " after t")
    return plan^


def _asked_program(mut asked: AskedSteps, kind: Int, handle: Int, name: String, n: Int, rest: Int, numbers: String) raises -> List[Float32]:
    """Lane w1253: a program of (t, y, `rest` numbers) of a call whose programs are replayed; its point holds them all (args are a
    trajectory's own: dde/field.mojo `_asked`)."""
    var plan = asked.admit(kind, handle, name, n, rest, numbers)
    asked.points[kind] = 1 + n + rest
    return plan^


def _delayed_program(mut asked: AskedSteps, kind: Int, mut given: GivenProgram, name: String, n: Int, lags: Int, nargs: Int, where: String) raises -> List[Float32]:
    """The plan of f or of the events, a program of (t, y, the delayed states, args). One that takes as many numbers more as the
    derivatives at the delayed times would be is refused as a neutral equation."""
    if asked.on:
        return _asked_program(asked, kind, given.handle, name, n, lags * n + nargs, "the " + String(lags) + " delayed states and args together")
    try:
        return stepper_checked(given.take(where, stepper_wrong(name)), name, n, lags * n + nargs, where, False,
                               "the " + String(lags) + " delayed states and args together")
    except problem:  # (the counts differ: which refusal it is; error path only)
        var plan = opt_objective_plan(given.handle, where, stepper_wrong(name))
        var more = um_plan_header(plan, UH_D) - 1 - n - lags * n - nargs
        var formed = um_plan_header(plan, UH_NIN) > 2 and um_plan_header(plan, uh_in_size(0)) == 1 and um_plan_header(plan, uh_in_size(1)) == n
        if formed and more >= n and more <= lags * n and more % n == 0:
            raise Error("ValueError: " + where + ": the program of " + name + " takes " + String(more) + " numbers more than t, y, the "
                        + String(lags) + " delayed states and args hold. If they are y'(t - tau), the derivative at a delayed time: neutral "
                        + "delay equations are not supported, " + name + " takes t, y, the state at t less each delay, and args. If they are "
                        + "parameters, give them in args")
        raise problem^


def _breaks[W: DType](delays: List[Float64], span: Float64, gap: Float64, orders: Int) raises -> List[Scalar[W]]:
    """The times inside the interval at which a derivative of the solution jumps, ascending, as times since t0: the sums of one delay, of
    two, .. of `orders` of them, two nearer than `gap` as one. (Every sum of one more raises the derivative that jumps by one.)"""

    def ascending(a: Float64, b: Float64) {imm gap} -> Bool:
        _ = gap
        return a < b

    var every = List[Float64]()
    var last: List[Float64] = [0.0]
    for _ in range(orders):  # small-loop(the orders: at most the method's)
        if len(last) == 0 or len(every) + len(last) * len(delays) > _MOST_BREAKS:
            break
        var next = List[Float64]()
        for b in range(len(last)):  # admission: the sums of one delay less
            for j in range(len(delays)):  # small-loop(the delays)
                var t = last[b] + delays[j]
                if t < span - gap:
                    next.append(t)
        sort(Span(next), ascending)
        last = _apart(next, gap)
        every.extend(last.copy())
    sort(Span(every), ascending)
    var kept = _apart(every, gap)
    var times = List[Scalar[W]](capacity=len(kept))
    for k in range(len(kept)):  # admission: as the bodies read them
        times.append(oword[W](kept[k]))
    return times^


def _apart(times: List[Float64], gap: Float64) -> List[Float64]:
    """Ascending times, those nearer than `gap` to the one kept before them left out."""
    var kept = List[Float64](capacity=len(times))
    for k in range(len(times)):  # admission: the times
        if len(kept) == 0 or times[k] - kept[len(kept) - 1] > gap:
            kept.append(times[k])
    return kept^


struct _Numbers(Movable):
    """args or history_args: how many numbers a trajectory has, and whether each has its own."""

    var each: Bool
    var rows: Int
    var count: Int

    def __init__(out self, a: F5IntPtr, q: F5IntPtr, k: Int, name: String, where: String) raises:
        self.each = False
        self.rows = 1
        self.count = 0
        if a[unsafe_offset=k] == 0:
            return
        var shape = opt_shape(q, k)
        if len(shape) > 2:
            raise Error("ValueError: " + where + ": " + name + " must hold a trajectory's numbers, (count,), or a row for each of a batch, "
                        + "(B, count), got shape " + f5_shape_text(shape))
        self.count = f5_count(shape)
        if len(shape) == 2:
            self.each = True
            self.rows = shape[0]
            self.count = shape[1]


struct _Admitted[W: DType](Movable):
    """A call read and laid out, and what the answer needs of it."""

    var call: DdeCallOf[Self.W]
    var given_y0: StepperGiven[Self.W]  # y0, args and history_args in the call's word, which the run reads
    var given_args: StepperGiven[Self.W]
    var given_hist: StepperGiven[Self.W]
    var clock: StepperTime[Self.W]
    var work: Int
    var batch: Bool
    var notices: List[String]
    var asked: AskedSteps  # lane w1253: the programs where one of them calls the library (off: none does)

    def __init__(out self, var call: DdeCallOf[Self.W], var given_y0: StepperGiven[Self.W], var given_args: StepperGiven[Self.W],
                 var given_hist: StepperGiven[Self.W], clock: StepperTime[Self.W], work: Int, batch: Bool, var notices: List[String]):
        self.given_y0 = given_y0^
        self.given_args = given_args^
        self.given_hist = given_hist^
        self.asked = AskedSteps()
        self.call = call^
        self.clock = clock.copy()
        self.work = work
        self.batch = batch
        self.notices = notices^

    def state_shape(self) -> List[Int]:
        """One trajectory's state, or a row a trajectory."""
        var shape = List[Int]()
        if self.batch:
            shape.append(self.call.p[DP_COUNT])
        shape.append(self.call.p[DP_N])
        return shape^

    def answer_shape(self) -> List[Int]:
        """y at t_eval."""
        var shape = self.state_shape()
        shape.append(self.call.p[DP_NT])
        return shape^


def _batch_size(name: String, rows: Int, mut count: Int, mut batch: Bool, mut named: String, where: String) raises:
    """A batched argument's rows beside those of the ones before it."""
    if batch and rows != count:
        raise Error("ValueError: " + where + ": " + name + " holds " + String(rows) + " trajectories and " + named + " " + String(count))
    if rows < 1 or rows > _MOST_TRAJECTORIES:
        raise Error("ValueError: " + where + ": " + name + " is empty, or holds more than 2147483647 trajectories")
    batch = True
    count = rows
    named = name.copy()


def _admit[W: DType](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, where: String, pulls: Bool, resets: ResetsGiven) raises -> _Admitted[W]:
    """solve_dde's arguments, which solve_dde_vjp shares but for `resets`."""
    if a[unsafe_offset=_A_SPAN] == 0:
        raise Error("TypeError: " + where + ": t_span is required")
    var clock = stepper_span[W](a[unsafe_offset=_A_SPAN], opt_shape(q, _A_SPAN), where)
    if not (clock.tf > clock.t0) or not uge(clock.span, stepper_tiny[W]()):
        raise Error("ValueError: " + where + ": t_span must end after it starts: the history is the solution before t0, and a delay "
                    + "equation is followed toward later times")
    var times = List[Scalar[W]]()
    var stepwise = a[unsafe_offset=_A_EVAL] == 0
    if not stepwise:
        times = stepper_times[W](f5_floats(a[unsafe_offset=_A_EVAL]), opt_shape(q, _A_EVAL), clock.t0, clock.tf)
        if len(times) == 0:
            raise Error("ValueError: " + where + ": t_eval is empty")
    # the programs, and the sizes they state
    var args = _Numbers(a, q, _A_ARGS, "args", where)
    var hist_args = _Numbers(a, q, _A_HIST_ARGS, "history_args", where)
    if q[unsafe_offset=_I_F] == 0:
        raise Error("TypeError: " + where + ": give f, a mojolearn.optimize.UserObjective over a saved mojolearn.ops program of t, y and "
                    + "the delayed states that answers dy/dt")
    var form = q[unsafe_offset=_I_DELAYS]
    # lane w1253: once a call. Where one of the call's programs calls the library, each of them is replayed. Each program is
    # looked up here, once, and its plan taken below
    var asked = AskedSteps()
    var own_f = GivenProgram(q[unsafe_offset=_I_F])
    var own_history = GivenProgram(q[unsafe_offset=_I_HISTORY])
    var own_events = GivenProgram(q[unsafe_offset=_I_EVENTS])
    var own_delays = GivenProgram(q[unsafe_offset=_I_DELAYS_HANDLE] if form == DELAYS_PROGRAM else 0)
    if own_f.asks() or own_history.asks() or own_events.asks() or own_delays.asks():
        if W != DType.float32:
            raise Error("ValueError: " + where + ": a program of this call calls functions of the library, which is run in float32: leave "
                        + "dtype to its default")
        asked.on = True
        asked.where = where.copy()
    var history = _history_program(asked, own_history, hist_args.count, where)
    var n = um_plan_header(history, UH_OUTN)
    if form == DELAYS_NONE:
        raise Error("TypeError: " + where + ": give delays: a number, one for each delay, or a mojolearn.optimize.UserObjective over a saved "
                    + "mojolearn.ops program of t and y that answers them")
    var delays = List[Float64]()
    var tau = List[Float32]()  # their program's plan
    var lags: Int
    if form == DELAYS_PROGRAM:
        if asked.on:
            tau = _asked_program(asked, STEP_ASK_DELAYS, q[unsafe_offset=_I_DELAYS_HANDLE], "delays", n, args.count, "args")
        else:
            tau = stepper_checked(own_delays.take(where, stepper_wrong("delays")), "delays", n, args.count, where, False)
        lags = um_plan_header(tau, UH_OUTN)
    else:
        if form == DELAYS_NUMBER:
            delays.append(f[unsafe_offset=_F_DELAY])
        else:
            for j in range(q[unsafe_offset=_I_DELAYS_COUNT]):  # admission: the delays
                delays.append(f5_floats(a[unsafe_offset=_A_DELAYS])[unsafe_offset=j])
        lags = len(delays)
        if lags < 1:
            raise Error("ValueError: " + where + ": delays is empty: an equation without a delay is integrate.solve_ivp's")
    var gap = _gap[W]() * onumber(clock.span)
    var least = Float64(_nd_inf())
    var largest = 0.0
    for j in range(len(delays)):  # admission: the delays
        if not (delays[j] > 0.0) or not ult(oword[W](delays[j]), upos_inf[W]()):
            raise Error("ValueError: " + where + ": every delay must be a positive finite number, got " + String(delays[j])
                        + " (y(t) itself is f's second input)")
        if not (delays[j] > gap):
            raise Error("ValueError: " + where + ": the delay " + String(delays[j]) + " is under "
                        + ("2**-49 of the interval, float64's" if W == DType.uint64 else "2**-20 of the interval, float32's") + " resolution of it")
        least = min(least, delays[j])
        largest = max(largest, delays[j])
    var fun = _delayed_program(asked, STEP_ASK_FUN, own_f, "f", n, lags, args.count, where)
    if um_plan_header(fun, UH_OUTN) != n:
        raise Error("ValueError: " + where + ": the program of f answers " + String(um_plan_header(fun, UH_OUTN)) + " values; dy/dt has the "
                    + String(n) + " of the history's state")
    var events = List[Float32]()
    var ne = 0
    if q[unsafe_offset=_I_EVENTS] != 0:
        events = _delayed_program(asked, STEP_ASK_EVENTS, own_events, "events", n, lags, args.count, where)
        ne = um_plan_header(events, UH_OUTN)
    elif a[unsafe_offset=_A_TERMINAL] != 0 or a[unsafe_offset=_A_DIRECTION] != 0:
        raise Error("ValueError: " + where + ": terminal and direction describe events, and none are given")
    var terminal_shape = opt_shape(q, _A_TERMINAL) if a[unsafe_offset=_A_TERMINAL] != 0 else List[Int]()
    var direction_shape = opt_shape(q, _A_DIRECTION) if a[unsafe_offset=_A_DIRECTION] != 0 else List[Int]()
    var limits = stepper_limits(stepper_attribute(a[unsafe_offset=_A_TERMINAL], terminal_shape, ne, "terminal", where))
    var direction = stepper_attribute(a[unsafe_offset=_A_DIRECTION], direction_shape, ne, "direction", where)
    var gates = ne
    if resets.on:
        resets_scheduled(resets, asked.on, where, ne, direction, limits)
    # the trajectories
    var count = 1
    var batch = False
    var named = String("")
    var jump = a[unsafe_offset=_A_Y0] != 0
    var y0_words = 0
    var y0_each = False
    var y0_there = jump and on_device(q[unsafe_offset=_I_DTYPE + _A_Y0])
    if jump:
        var shape = opt_shape(q, _A_Y0)
        if (len(shape) != 1 and len(shape) != 2) or shape[len(shape) - 1] != n:
            raise Error("ValueError: " + where + ": y0 must be the state at t0, (" + String(n) + ",), or a row for each of a batch, (B, "
                        + String(n) + "), got shape " + f5_shape_text(shape) + "; the program of history answers " + String(n) + " values")
        y0_words = n
        if len(shape) == 2:
            _batch_size("y0", shape[0], count, batch, named, where)
            y0_words = count * n
            y0_each = True
    var given_y0 = StepperGiven[W](a[unsafe_offset=_A_Y0], y0_words, q[unsafe_offset=_I_DTYPE + _A_Y0])
    if jump and not stepper_finite[W](given_y0.address, y0_words, y0_there):
        raise Error("ValueError: " + where + ": every component of y0 must be finite")
    if args.each:
        _batch_size("args", args.rows, count, batch, named, where)
    if hist_args.each:
        _batch_size("history_args", hist_args.rows, count, batch, named, where)
    var given_args = StepperGiven[W](a[unsafe_offset=_A_ARGS], args.rows * args.count, q[unsafe_offset=_I_DTYPE + _A_ARGS])
    var given_hist = StepperGiven[W](a[unsafe_offset=_A_HIST_ARGS], hist_args.rows * hist_args.count, q[unsafe_offset=_I_DTYPE + _A_HIST_ARGS])
    # the steps' rules
    var notices = List[String]()
    var method = q[unsafe_offset=_I_METHOD]
    var max_step = f[unsafe_offset=_F_MAX]
    if not (max_step > 0.0):
        raise Error("ValueError: `max_step` must be positive.")
    var tol = List[Scalar[W]](capacity=2 * n)
    stepper_tolerance(a[unsafe_offset=_A_RTOL], q[unsafe_offset=_I_RTOL], q[unsafe_offset=_I_RTOL_COUNT], f[unsafe_offset=_F_RTOL], n,
                      "ValueError: " + where + ": rtol must be a number or hold one for each of the " + String(n) + " components of the state", tol)
    stepper_rtol_floor(tol, n, notices)
    stepper_tolerance(a[unsafe_offset=_A_ATOL], q[unsafe_offset=_I_ATOL], q[unsafe_offset=_I_ATOL_COUNT], f[unsafe_offset=_F_ATOL], n,
                      "ValueError: `atol` has wrong shape.", tol)
    for i in range(n, 2 * n):  # admission: atol
        if not uge(tol[i], Scalar[W](0)):
            raise Error("ValueError: `atol` must be positive.")
    var first_step = stepper_first_step(q[unsafe_offset=_I_FIRST_GIVEN] != 0, f[unsafe_offset=_F_FIRST], clock)
    # the words
    var p = List[Int](length=DP_LEN, fill=0)
    var c = List[Scalar[W]](length=DC_HEAD, fill=Scalar[W](0))
    var longest = min(max_step, least)  # (of a program's delays: each step asks them)
    c[DC_T0] = oword[W](clock.t0)
    c[DC_SPAN] = clock.span
    c[DC_MAX_STEP] = omax(oword[W](longest), stepper_tiny[W]())
    c[DC_FIRST_STEP] = first_step
    c[DC_REACH] = oword[W](largest)
    c[DC_GAP] = oword[W](1.25 * gap)  # (two spacings more: a time `_apart` joined to the one before it is passed there after rounding too)
    p[DP_N] = n
    p[DP_LAGS] = lags
    p[DP_NARGS] = args.count
    p[DP_NHIST] = hist_args.count
    p[DP_NT] = len(times)
    p[DP_NE] = ne
    p[DP_METHOD] = method
    p[DP_PB] = len(c)
    c.extend(tol^)
    if method == PK_METHOD_RK23:
        c.extend(rk23_words[W]())
    elif method == PK_METHOD_DOP853:
        c.extend(dop853_words[W]())
    p[DP_ORDER] = 3 if method == PK_METHOD_RK23 else (8 if method == PK_METHOD_DOP853 else 5)
    p[DP_F_SLOTS] = um_plan_header(fun, UH_SLOTS)
    p[DP_HIST_SLOTS] = um_plan_header(history, UH_SLOTS)
    var by_program = form == DELAYS_PROGRAM
    p[DP_BY_PROGRAM] = 1 if by_program else 0
    p[DP_TAU_SLOTS] = um_plan_header(tau, UH_SLOTS) if by_program else 0
    p[DP_GATES] = gates
    p[DP_EVENT_SLOTS] = um_plan_header(events, UH_SLOTS) if gates > 0 else 0
    # one trajectory's operations: a step's evaluations, each with its delays and its delayed states
    var rows = ode_rk_rows(method)
    var lookups = lags * max(program_work(history), 3 * rows * n)
    var step_work = rows * (program_work(fun) + (program_work(tau) if by_program else 0) + lookups + 3 * rows * n)
    var expected = max(Int(min(onumber(clock.span) / longest, 1e9)), 32)
    var work = (expected + len(times) // 4) * step_work
    p[DP_F] = len(c)
    stepper_plan(c, fun, own_f.wide)
    p[DP_HIST] = len(c)
    stepper_plan(c, history, own_history.wide)
    p[DP_TAU] = len(c)
    stepper_plan(c, tau, own_delays.wide)
    for j in range(len(delays)):  # admission: or the delays' numbers
        c.append(oword[W](delays[j]))
    p[DP_EVENTS] = len(c)
    stepper_plan(c, events, own_events.wide)
    p[DP_TIMES] = len(c)
    c.extend(times^)
    p[DP_SIGNS] = len(c)
    for e in range(ne):  # small-loop(the events)
        c.append(oword[W](direction[e]))
    p[DP_LIMITS] = len(c)
    for e in range(ne):  # small-loop(the events)
        c.append(stepper_int[W](word_int(limits[e])))
    p[DP_JUMP] = 1 if jump else 0
    if resets.on and len(resets.program) > 0:
        var slots = 0
        var words = "the " + String(lags) + " delayed states and args together"
        p[DP_TIMED_ROWS] = 1 if resets_rows(resets, n, lags * n + args.count, gates, where, words, slots) else 0
        p[DP_RESET_SLOTS] = slots
        p[DP_RESET] = len(c)
        stepper_plan(c, resets.program, resets.wide)
    var breaks = List[Scalar[W]]()
    if not by_program:
        # (the derivative that jumps at t0 is the first, or the state itself with y0: a sum of m delays raises it by m)
        breaks = _breaks[W](delays, clock.tf - clock.t0, gap, p[DP_ORDER] - (0 if jump or len(resets.program) > 0 else 1))
    if resets.on:  # (the times are then the trajectory's own; the lists of two jumps of the state at once: dde/solve_body.mojo `_remember`)
        p[DP_RESETS] = 1
        p[DP_SEEN_MOST] = 2 * (len(breaks) + 1)
        breaks = resets_dues(resets, clock, gates, where)
    p[DP_BREAKS] = len(c)
    p[DP_NBREAKS] = len(breaks)
    c.extend(breaks^)
    p[DP_LAUNCH] = stepper_launch[W](DD_LAUNCH, step_work * (4 if pulls else 1))  # (a step backward is some four forward)
    # a program's delays may reach back to t0 at any time; the solver's own steps are answered from the rows; the gradient reads them all
    p[DP_KEEP] = 1 if by_program or stepwise or pulls else 0
    p[DP_PULL] = 1 if pulls else 0
    p[DP_ROOM] = _room(p[DP_KEEP] != 0, min(largest, onumber(clock.span)), longest)
    p[DP_HITS_ROOM] = 16 + ne if ne > 0 else 0
    p[DP_ARGS_EACH] = 1 if args.each else 0
    p[DP_HIST_EACH] = 1 if hist_args.each else 0
    p[DP_Y0_EACH] = 1 if y0_each else 0
    p[DP_COUNT] = count
    if asked.on:
        # lane w1253: a program's scratch is its inputs, then its answer (dde/field.mojo `_asked`); a run of the kernel's solve is
        # one step, kept before it (dde/solve_body.mojo `dd_asked`); the tapes' place is set a round
        p[DP_F_SLOTS] = asked.points[STEP_ASK_FUN] + n
        p[DP_HIST_SLOTS] = asked.points[STEP_ASK_HISTORY] + n
        p[DP_TAU_SLOTS] = asked.points[STEP_ASK_DELAYS] + lags if by_program else 0
        p[DP_EVENT_SLOTS] = asked.points[STEP_ASK_EVENTS] + ne if ne > 0 else 0
        p[DP_LAUNCH] = 1
        p[DP_ASKS] = len(c)
        if pulls:  # (lane w1265: the backward pass asks pulls; the points hold every number of a program already)
            asked.whole_points(STEP_ASK_FUN, 0)
        p[DP_ASK_ROOM] = asked.room()
        p[DP_ASK_D] = 1
        for k in range(len(asked.points)):  # small-loop(the programs' kinds)
            p[DP_ASK_D] = max(p[DP_ASK_D], asked.points[k])
        if pulls:
            p[DP_ASK_D] = asked.point_words()
    dd_layout(p)
    if p[DP_WORDS] > DD_MOST_WORDS:
        raise _too_long(where)
    var y0_array = DdeArray(given_y0.address, y0_words, y0_there)
    var args_array = DdeArray(given_args.address, args.rows * args.count,
                              args.count > 0 and on_device(q[unsafe_offset=_I_DTYPE + _A_ARGS]))
    var hist_array = DdeArray(given_hist.address, hist_args.rows * hist_args.count,
                              hist_args.count > 0 and on_device(q[unsafe_offset=_I_DTYPE + _A_HIST_ARGS]))
    var there = y0_array.there or args_array.there or hist_array.there
    if pulls and a[unsafe_offset=_A_GIVEN] != 0:
        there = there or on_device(q[unsafe_offset=_I_DTYPE + _A_GIVEN])
    var call = DdeCallOf[W](p^, c^, y0_array, args_array, hist_array, there)
    call.cuts = not batch and not stepwise
    var admitted = _Admitted[W](call^, given_y0^, given_args^, given_hist^, clock, work, batch, notices^)
    swap(admitted.asked, asked)
    return admitted^


def _room(keeps: Bool, reach: Float64, longest: Float64) -> Int:
    """THE FIRST LENGTH OF A HISTORY BUFFER, in steps. The steps that end within the largest delay's reach are needed, and no step is longer
    than `longest`: so at least reach / longest of them, twice that for the shorter ones the error asks for, and sixteen. Where every
    step is kept, 64. A buffer that fills is made twice as long as often as it has to be."""
    if keeps:
        return 64
    return 2 * Int(ceil(min(reach / longest, 1e9))) + 16


def _too_long(where: String) -> Error:
    return Error("MemoryError: " + where + ": the steps this solve has to keep (those within the largest delay; every one where a program gives the "
                 + "delays, without t_eval, or for the gradient) need more than 2147483647 numbers for one trajectory: a shorter interval, "
                 + "or looser tolerances")


def _run[W: DType, //](mut admitted: _Admitted[W], pulls: Bool, where: String) raises:
    """The call on this library's column. It waits for its launches: the arrays that `admitted` holds converted are read by then."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        if admitted.asked.on:  # lane w1253: one test a call
            comptime if W == DType.float32:  # (`_admit` refuses such a program in float64)
                dde_run_host_asked(rebind[DdeCall](admitted.call), admitted.asked, pulls)
        else:
            dde_run_host(admitted.call, admitted.work * (4 if pulls else 1), pulls)
    else:
        dde_run_device(admitted.call, pulls, admitted.asked)
    for b in range(len(admitted.call.fail)):  # PACK: the trajectories' numbers
        if Int(admitted.call.fail[b]) == DD_TOO_LONG:
            raise _too_long(where)


def _message(state: Int, fail: Int) -> String:
    if state == DD_DONE:
        return "The solver successfully reached the end of the integration interval."
    if state == DD_ENDED:
        return "A termination event occurred."
    if fail == DD_VANISHED:
        return "A delay is not positive, or fell below the shortest step: the solution would be read where it is not known yet."
    if fail == PK_ODE_TOO_SMALL:
        return "Required step size is less than spacing between numbers."
    if fail == DD_CROWDED:
        return String(HYBRID_CROWDED_TEXT)
    if fail == DD_NOT_FINITE:
        return String(HYBRID_NOT_FINITE_TEXT)
    return "The solution is no longer finite."


def _event_fields[W: DType, //](call: DdeCallOf[W], clock: StepperTime[W], batch: Bool, mut fields: List[ResultArray],
                                mut nesting: ResultNesting) raises:
    """t_events and y_events, and with resets y_resets, solve_ivp's: a list with one array an event; a batch's arrays hold a row a trajectory, as
    long as the longest, NaN past a trajectory's own events."""
    var n = call.p[DP_N]
    var ne = call.p[DP_NE]
    var count = call.p[DP_COUNT]
    var wide = call.p[DP_HIT]
    var names: List[String] = ["t_events", "y_events"]
    if call.p[DP_RESETS] != 0:
        names.append("y_resets")
    var own = List[Int](length=ne * count, fill=0)
    var most = List[Int](length=ne, fill=0)
    for b in range(count):  # PACK: the trajectories
        for r in range(len(call.hits[b]) // wide):  # PACK: its events, in the order of their times
            var e = word_int(call.hits[b][r * wide])
            own[e * count + b] += 1
            most[e] = max(most[e], own[e * count + b])
    var places = List[Int](capacity=len(names) * ne)  # each event's t_events, then each one's y_events, then its y_resets
    for part in range(len(names)):  # small-loop(the times, then the states)
        for e in range(ne):  # small-loop(the events)
            var shape = List[Int]()
            if batch:
                shape.append(count)
            shape.append(most[e])
            if part > 0:
                shape.append(n)
            var name = names[part] + "." + String(e)
            var field = f5_field(name^, MEMBER_F64 if part == 0 else stepper_dtype[W](), shape, False)
            places.append(f5_addr(field))
            fields.append(field^)
    # one walk over the events puts each into its two fields (it was a walk a field)
    var made = List[Int](length=ne, fill=0)
    for b in range(count):  # PACK: the trajectories
        for r in range(len(call.hits[b]) // wide):  # PACK: its events
            var e = word_int(call.hits[b][r * wide])
            var at = b * most[e] + made[e]
            made[e] += 1
            f5_floats(places[e])[unsafe_offset=at] = clock.at(call.hits[b][r * wide + 1])
            for part in range(1, len(names)):  # small-loop(the state before it, and after its reset)
                for i in range(n):  # PACK: one event's state
                    stepper_words[W](places[part * ne + e])[unsafe_offset=at * n + i] = call.hits[b][r * wide + 2 + (part - 1) * n + i]
        for e in range(ne):  # small-loop(the events)
            for g in range(b * most[e] + made[e], (b + 1) * most[e]):  # PACK: past its own
                f5_floats(places[e])[unsafe_offset=g] = Float64(_nd_nan())
                for part in range(1, len(names)):  # small-loop(as above)
                    for i in range(n):  # PACK: a state
                        stepper_words[W](places[part * ne + e])[unsafe_offset=g * n + i] = unan[W]()
            made[e] = 0
    for part in range(len(names)):  # small-loop(the lists)
        nesting.as_list(names[part], ne)


def _step_fields[W: DType, //](call: DdeCallOf[W], clock: StepperTime[W], batch: Bool, y_stays: Bool, mut fields: List[ResultArray],
                               mut nesting: ResultNesting) raises:
    """t and y at the solver's own steps: arrays for one trajectory, for a batch lists with one array a trajectory, since each takes its own steps.
    `y_stays`: the run left y on the device."""
    var n = call.p[DP_N]
    var count = call.p[DP_COUNT]
    var t_at = List[Int](capacity=count)
    var y_at = List[Int](capacity=count)
    var total = 0
    for b in range(count):  # PACK: the trajectories' fields
        var m = Int(call.taken[b]) + 1
        total += m
        var field = f5_field("t." + String(b) if batch else String("t"), MEMBER_F64, List[Int](length=1, fill=m), False)
        t_at.append(f5_addr(field))
        fields.append(field^)
    if not y_stays:
        for b in range(count):  # PACK: as above
            var shape: List[Int] = [n, Int(call.taken[b]) + 1]
            var field = f5_field("y." + String(b) if batch else String("y"), stepper_dtype[W](), shape, False)
            y_at.append(f5_addr(field))
            fields.append(field^)
    var rows = Int(call.steps.unsafe_ptr())
    var taken = call.taken.copy()

    def pack(b: Int) {imm rows, imm taken, imm t_at, imm y_at, imm clock, imm n, imm y_stays}:
        ref own = MutPointer[List[Scalar[W]], MutUntrackedOrigin](unsafe_from_address=rows)[unsafe_offset=b]
        var m = Int(taken[b]) + 1
        var t = f5_floats(t_at[b])
        for k in range(m):  # PACK: its times
            t[unsafe_offset=k] = clock.at(own[k])
        if y_stays:
            return
        var y = stepper_words[W](y_at[b])
        for k in range(n * m):  # PACK: its states
            y[unsafe_offset=k] = own[m + k]

    host_parallelize(pack, count, total * (1 + n))
    _ = len(call.steps)
    if batch:
        nesting.as_list("t", count)
        nesting.as_list("y", count)


def _reached_fields[W: DType, //](call: DdeCallOf[W], mut fields: List[ResultArray]) raises:
    """One trajectory that a terminal event ended, or that failed, before the last time of t_eval: t and y with the times it reached alone,
    as solve_ivp answers. `fields`: the whole t, and the whole y unless it is the device's (dde/run_device.mojo `_cut`)."""
    var n = call.p[DP_N]
    var nt = call.p[DP_NT]
    var kept = Int(call.reached[0])
    var t_out = f5_field("t", MEMBER_F64, List[Int](length=1, fill=kept), False)
    var times = f5_floats(f5_addr(fields[0]))
    for k in range(kept):  # PACK: the times
        f5_floats(f5_addr(t_out))[unsafe_offset=k] = times[unsafe_offset=k]
    swap(fields[0], t_out)
    if call.there and kept > 0:
        return  # (y is the device's)
    var shape: List[Int] = [n, kept]
    var y_out = f5_field("y", stepper_dtype[W](), shape, False)
    if call.there:  # (no time was reached: a host field without a column)
        fields.append(y_out^)
        return
    var whole = stepper_words[W](f5_addr(fields[1]))
    for i in range(n):  # PACK: a row a component
        for k in range(kept):  # PACK: its columns
            stepper_words[W](f5_addr(y_out))[unsafe_offset=i * kept + k] = whole[unsafe_offset=i * nt + k]
    swap(fields[1], y_out)


def _solve[W: DType](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    var where = String("mojolearn.dde.solve_dde")
    var resets = resets_of(a, q, _A_EVENT_TIMES, q[unsafe_offset=_I_RESET], where)
    var admitted = _admit[W](a, q, f, where, False, resets)
    var fields = List[ResultArray]()
    var nesting = ResultNesting()
    var nt = admitted.call.p[DP_NT]
    var count = admitted.call.p[DP_COUNT]
    var there = admitted.call.there
    if nt > 0:
        var t_out = f5_field("t", MEMBER_F64, List[Int](length=1, fill=nt), False)
        for k in range(nt):  # PACK: the times
            f5_floats(f5_addr(t_out))[unsafe_offset=k] = f5_floats(a[unsafe_offset=_A_EVAL])[unsafe_offset=k]
        fields.append(t_out^)
        var shape = admitted.answer_shape()
        if there:
            admitted.call.ys = admitted.call.made.make(String("y"), stepper_dtype[W](), shape, stepper_bytes[W]() * f5_count(shape), 1)
        else:
            fields.append(f5_field("y", stepper_dtype[W](), shape, False))
            admitted.call.ys = f5_addr(fields[1])
    admitted.call.steps_stay = there and not admitted.batch  # (a batch's own steps are a list of host arrays)
    _run(admitted, False, where)
    if admitted.call.cuts and Int(admitted.call.reached[0]) < nt:
        _reached_fields(admitted.call, fields)
    if nt == 0:
        _step_fields(admitted.call, admitted.clock, admitted.batch, admitted.call.steps_stay, fields, nesting)
    admitted.call.made.give_into(fields)
    if admitted.call.p[DP_NE] > 0:
        _event_fields(admitted.call, admitted.clock, admitted.batch, fields, nesting)
    var nested = nesting.fields()
    for k in range(len(nested)):  # small-loop(the three nesting fields)
        fields.append(nested[k].copy())
    var one = List[Int]()
    if admitted.batch:
        one.append(count)
    var nfev = f5_field("nfev", MEMBER_I32, one, False)
    var status = f5_field("status", MEMBER_I32, one, False)
    var success = f5_field("success", MEMBER_U8, one, True)
    var texts = List[String](capacity=count)
    for b in range(count):  # PACK: the trajectories' numbers
        var state = Int(admitted.call.state[b])
        f5_words32(f5_addr(nfev))[unsafe_offset=b] = admitted.call.nfev[b]
        f5_words32(f5_addr(status))[unsafe_offset=b] = Int32(0 if state == DD_DONE else (1 if state == DD_ENDED else -1))
        if state == DD_DONE or state == DD_ENDED:
            f5_flags(f5_addr(success))[unsafe_offset=b] = UInt8(1)
        texts.append(_message(state, Int(admitted.call.fail[b])))
    fields.append(nfev^)
    fields.append(status^)
    fields.append(f5_text_field("message", texts, 1 if admitted.batch else 0))
    fields.append(success^)
    _tell(admitted.notices, fields)
    f5_mint(fields^, result)


def _tell(notices: List[String], mut fields: List[ResultArray]) raises:
    if len(notices) > 0:
        result_notices_append(fields, notices, List[Int](length=len(notices), fill=MEMBER_NOTICE_CATEGORY_USER))


def _vjp[W: DType](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """solve_dde_vjp: the forward pass again with every step kept, then backward, both in the word W."""
    var where = String("mojolearn.dde.solve_dde_vjp")
    if a[unsafe_offset=_A_EVAL] == 0 or a[unsafe_offset=_A_GIVEN] == 0:
        raise Error("TypeError: " + where + ": t_eval and grad_y are required: the gradient is given at the times of t_eval")
    var admitted = _admit[W](a, q, f, where, True, ResetsGiven())
    var shape = admitted.answer_shape()
    var given = opt_shape(q, _A_GIVEN)
    # (one trajectory's y may hold fewer times than t_eval: how many is known when it has been solved, below)
    var columns = admitted.call.p[DP_NT]
    if admitted.call.cuts and len(given) == 2 and given[1] < columns:
        columns = given[1]
        shape[1] = columns
    if f5_shape_text(given) != f5_shape_text(shape):
        raise Error("ValueError: " + where + ": grad_y has the shape of solve_dde's y, " + f5_shape_text(shape) + ", got " + f5_shape_text(given))
    admitted.call.p[DP_GIVEN] = columns
    var count = admitted.call.p[DP_COUNT]
    var given_y = StepperGiven[W](a[unsafe_offset=_A_GIVEN], f5_count(shape), q[unsafe_offset=_I_DTYPE + _A_GIVEN])
    admitted.call.given = DdeArray(given_y.address, f5_count(shape), on_device(q[unsafe_offset=_I_DTYPE + _A_GIVEN]))
    var there = admitted.call.there
    var names: List[String] = ["grad_y0", "grad_args", "grad_history_args"]
    var sizes: List[Int] = [admitted.call.p[DP_N], admitted.call.p[DP_NARGS], admitted.call.p[DP_NHIST]]
    var places = List[Int](length=3, fill=0)
    var fields = List[ResultArray]()
    for k in range(3):  # small-loop(the three gradients; args and history_args only where they are given)
        if sizes[k] == 0:
            continue
        var own = List[Int]()  # a row a trajectory
        if admitted.batch:
            own.append(count)
        own.append(sizes[k])
        if there:
            places[k] = admitted.call.made.make(names[k].copy(), stepper_dtype[W](), own, stepper_bytes[W]() * count * sizes[k], 0)
        else:
            var field = f5_field(names[k].copy(), stepper_dtype[W](), own, False)
            places[k] = f5_addr(field)
            fields.append(field^)
    admitted.call.y0_bar = places[0]
    admitted.call.args_bar = places[1]
    admitted.call.hist_bar = places[2]
    _run(admitted, True, where)
    _ = given_y^  # (what the launches read: `_run` has waited for them)
    if admitted.call.cuts and Int(admitted.call.reached[0]) != columns:
        shape[1] = Int(admitted.call.reached[0])
        raise Error("ValueError: " + where + ": grad_y has the shape of solve_dde's y, which holds the times of t_eval the solve reached, "
                    + f5_shape_text(shape) + ", got " + f5_shape_text(given))
    admitted.call.made.give_into(fields)
    _tell(admitted.notices, fields)
    f5_mint(fields^, result)


def dde_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
                    sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.dde.functions.v1" (module note)."""
    try:
        if na != DDE_FN_ADDRESSES or np != DDE_FN_INTS or nf != DDE_FN_FLOATS or not aa or not pp or not ff or not result:
            raise Error("RuntimeError: mojolearn dde entry: the request layout differs")
        var a = f5_ints(aa)
        var q = f5_ints(pp)
        var f = f5_floats(ff)
        if operation == DDE_FN_SOLVE:
            if q[unsafe_offset=_I_WORD] == STEPPER_FLOAT64:  # (which word: one test a call)
                _solve[DType.uint64](a, q, f, result)
            else:
                _solve[DType.float32](a, q, f, result)
        elif operation == DDE_FN_VJP:
            if q[unsafe_offset=_I_WORD] == STEPPER_FLOAT64:  # (as above)
                _vjp[DType.uint64](a, q, f, result)
            else:
                _vjp[DType.float32](a, q, f, result)
        else:
            raise Error("RuntimeError: mojolearn dde entry: unknown operation " + String(operation))
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
