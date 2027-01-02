# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""integrate.forward_sensitivity BEHIND THE C INTERFACE (operation 23 of the optimize family's function entry): the solution of an initial value problem
and its derivative in y0 and in args, integrated together. ONE call of solve_ivp's own body (optimize/ivp_fn_entry.mojo `ivp_plan_of`,
optimize/stepper_answer.mojo) over the program of both (optimize/sensitivity_program.mojo): every step's error is the error of all N values, so the
derivative is controlled as the solution is.

THE REQUEST is solve_ivp's, without its jac and its adjoint: int 71 is which numbers the derivative is in (0 y0 and args, 1 y0, 2 args, 3 t0).
THE ANSWER: solve_ivp's fields, the (N, m) states cut into `y` (n, m), its first rows, and `dy` (n, K, m), the rest: both lie in order, two copies.
With events the integration finds them in z's first n values, and optimize/sensitivity_events.mojo makes their fields.
With `reset` (int 66) or `event_times` (address 7, int 69) the integration of z resets z: optimize/hybrid_program.mojo writes the program, S's part of it
the derivative across an event whose time moves (lane S5). With `reset_steps` (float 11, lane S14a) its last row takes the end of every step back.

MANY INITIAL STATES, (B, n) with t_eval: solve_ivp's own batch, each state with steps of its own, over rows [y0_b | S(t0)] of N values. The answer has the
states' axis in front.

A CALL THAT WAS LENT AN ARRAY reads it where it lies and leaves y and dy there: the rows' starts are laid by one launch from y0 and S(t0), which goes up
with the program (`sensitivity_start_kernel`).

THE WORD W (lane w1467; int 70, dtype) is solve_ivp's (optimize/ivp_fn_entry.mojo THE WORD OF A CALL): float32, or with dtype='float64' a float64 in every
form of the call: y0 and args as they were given, the numbers of fun, events and reset as they were written in each program of z, the steps, the events, and y,
dy and the events' derivatives in the answer. One compare a call.

CARE: once a call. State: none. Unsafe memory operations: none but the family's typed views of lent addresses."""
from std.math import ceildiv
from autograd.program_literals import ProgramLiterals
from core.device_lent import LentAnswers, device_view, lent_home
from core.fn_f5_shared import (
    F5FloatPtr, F5IntPtr, f5_addr, f5_count, f5_field, f5_floats, f5_ints, f5_mint, f5_shape_text,
)
from core.launch_words import launch_tid
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_USER
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.native_descriptor_abi import NativeDescriptorCall
from core.result_array import ResultArray, result_notices_append
from core.result_store import result_field_free
from optimize.asked_programs import GivenProgram
from optimize.device import _opt_ctx, _up_words
from optimize.fn_shared import opt_objective_record, opt_shape
from optimize.hybrid_call import resets_at_steps, resets_given
from optimize.hybrid_program import event_speed_record, reset_record, reset_rows_of
from optimize.ivp_fn_entry import (
    IVP_LENT_ARGS, IVP_LENT_Y0, _A_EVENT_TIMES, _F_RESET_STEPS, _I_EVENT_TIMES, _I_KEPT, _I_RESET, _I_WORD, _with_states, ivp_lent_bits, ivp_plan_of,
)
from optimize.ivp_lent import StepperGiven, StepperHeld
from optimize.lent_parts import I_DTYPE
from optimize.lsoda_table import LsodaOptions
from optimize.sensitivity_events import ResetPlans, event_answers, plan_at_rows
from optimize.sensitivity_program import event_record, event_slopes_record, event_values, sensitivity_record
from optimize.stepper_answer import stepper_answer
from optimize.stepper_call import STEPPER_FLOAT64, stepper_bytes, stepper_dtype, stepper_words
from optimize.stiff_call import stiff_named, stiff_slopes_run  # lane S11
from pkpd.width_steps import WPtr, oint, os, oword
from usermodel.lower import UmRecord, um_plan_header
from usermodel.words import UH_D, UH_OUTN

comptime OPTIMIZE_FN_SENSITIVITY = 23

comptime _WHERE = "mojolearn.integrate.forward_sensitivity"
comptime _I_WRT = 71
#: int 71's word of wrt='t0': the derivative in the time the solution starts at, alone
comptime _WRT_T0 = 3
comptime _I_FUN = 72
comptime _I_EVENTS = 73
comptime _A_SPARSITY = 6
comptime _ADDRESSES = 18
comptime _INTS = 86
comptime _TPB = 64


def sensitivity_start_kernel[W: DType](y0: WPtr[W], tail: WPtr[W], dst: WPtr[W], n: Int64, rest: Int64, own_tail: Int64, words: Int64):
    """The states' rows [y0_b | tail_b], n and `rest` numbers each, a thread a number; `own_tail` 0: one tail for every state."""
    var e = launch_tid()
    if e >= Int(words):
        return
    var b = e // (Int(n) + Int(rest))
    var i = e - b * (Int(n) + Int(rest))
    if i < Int(n):
        dst[unsafe_offset=e] = y0[unsafe_offset=b * Int(n) + i]
    else:
        dst[unsafe_offset=e] = tail[unsafe_offset=(b * Int(rest) if own_tail != 0 else 0) + i - Int(n)]


def sensitivity_cut_kernel[W: DType](src: WPtr[W], y: WPtr[W], dy: WPtr[W], first: Int64, behind: Int64, words: Int64):
    """The states' blocks [y_b | dy_b], `first` and `behind` numbers each, parted, a thread a number."""
    var e = launch_tid()
    if e >= Int(words):
        return
    var b = e // (Int(first) + Int(behind))
    var i = e - b * (Int(first) + Int(behind))
    if i < Int(first):
        y[unsafe_offset=b * Int(first) + i] = src[unsafe_offset=e]
    else:
        dy[unsafe_offset=b * Int(behind) + i - Int(first)] = src[unsafe_offset=e]


def sensitivity_run(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, table: NativeDescriptorCall, result: Int) raises:
    """`integrate.forward_sensitivity` (module note)."""
    if q[unsafe_offset=_I_WORD] == STEPPER_FLOAT64:  # which word, one test a call
        _sensitivity[DType.uint64](a, q, f, table, result)
    else:
        _sensitivity[DType.float32](a, q, f, table, result)


def _sensitivity[W: DType](asked: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, table: NativeDescriptorCall, result: Int) raises:
    """`sensitivity_run` in the word W. `asked`: the request's addresses, y0's and args' float32 or float64."""
    var where = String(_WHERE)
    if asked[unsafe_offset=0] == 0 or asked[unsafe_offset=1] == 0:
        raise Error("TypeError: " + where + ": t_span and y0 are required")
    var y_shape = opt_shape(q, 0)
    var is_batch = len(y_shape) == 2
    if (len(y_shape) != 1 and not is_batch) or f5_count(y_shape) < 1:
        raise Error("ValueError: " + where + ": y0 is one initial state, (n,), or a batch of them, (B, n); got shape " + f5_shape_text(y_shape))
    if is_batch and asked[unsafe_offset=2] == 0:
        raise Error("ValueError: " + where + ": a batch of initial states is answered at times they share: give t_eval")
    if q[unsafe_offset=_I_FUN] == 0:
        raise Error("TypeError: " + where + ": no function: give fun, a mojolearn.optimize.UserObjective over a saved mojolearn.ops program of t "
                    + "and y that answers dy/dt")
    var steps = resets_at_steps(f[unsafe_offset=_F_RESET_STEPS], q[unsafe_offset=_I_RESET], where)  # lane S14a
    var states = y_shape[0] if is_batch else 1
    var n = y_shape[len(y_shape) - 1]
    var numbers = f5_count(opt_shape(q, 3)) if asked[unsafe_offset=3] != 0 else 0
    var wrt = q[unsafe_offset=_I_WRT]
    if wrt == 2 and numbers == 0:
        raise Error("ValueError: " + where + ": wrt is 'args', and the call has none")
    var of_t0 = wrt == _WRT_T0
    var of_y0 = wrt != 2 and not of_t0
    var of_args = wrt != 1 and not of_t0 and numbers > 0
    if asked[unsafe_offset=_A_SPARSITY] != 0 or stiff_named(asked, q, f):  # lane S11: the derivatives beside large states (optimize/stiff_call.mojo), no joined program
        if of_t0:
            raise Error("ValueError: " + where + ": wrt='t0' is answered by the dense steps alone: give neither linear, jac_sparsity, linear_solver "
                        + "nor preconditioner")
        stiff_slopes_run[W](asked, q, f, of_y0, of_args, (n if of_y0 else 0) + (numbers if of_args else 0), result)
        return
    # y0 and args in the word W where they lie, themselves where they came in it, and the request with their places
    var y0_words = StepperGiven[W](asked[unsafe_offset=0], states * n, q[unsafe_offset=I_DTYPE])
    var args_words = StepperGiven[W](asked[unsafe_offset=3], numbers, q[unsafe_offset=I_DTYPE + 3])
    var places = _with_states(asked, y0_words.address, args_words.address)
    var a = f5_ints(Int(places.unsafe_ptr()))
    var record = opt_objective_record(q[unsafe_offset=_I_FUN], where,
                                      String("fun must be a mojolearn.optimize.UserObjective over a saved mojolearn.ops program"))
    var joined = sensitivity_record(record, n, numbers, of_y0, of_args, where, of_t0)
    var fun_exact = ProgramLiterals()  # (each program's numbers as they were written: usermodel/lower.mojo `um_widen_plan`)
    var own_fun = GivenProgram(q[unsafe_offset=_I_FUN], joined.lowered(List[Int](), fun_exact))
    swap(own_fun.wide, fun_exact)
    var columns = (n if of_y0 else 0) + (numbers if of_args else 0) + (1 if of_t0 else 0)
    var wide = n * (1 + columns)
    # the events' program of z, and the one of their derivatives
    var ne = 0
    var own_events = GivenProgram(0)
    var event_slopes = List[Float32]()
    var slopes_exact = ProgramLiterals()
    var events = UmRecord(List[Int64](), List[Float32](), List[Float32](), ProgramLiterals(), String(""))
    if q[unsafe_offset=_I_EVENTS] != 0:
        events = opt_objective_record(q[unsafe_offset=_I_EVENTS], where,
                                          String("events must be a mojolearn.optimize.UserObjective over one saved mojolearn.ops program"))
        ne = event_values(events, n, numbers, where)
        event_slopes = event_slopes_record(record, events, n, numbers, of_y0, of_args, where, of_t0).lowered(List[Int](), slopes_exact)
        var events_exact = ProgramLiterals()
        own_events = GivenProgram(q[unsafe_offset=_I_EVENTS], event_record(events, n, columns).lowered(List[Int](), events_exact))
        swap(own_events.wide, events_exact)
    # lane S5: the reset of z, and what the answer needs of it
    var own = LsodaOptions()
    var plans = ResetPlans()
    if q[unsafe_offset=_I_RESET] != 0 or a[unsafe_offset=_A_EVENT_TIMES] != 0:
        resets_given(0, a[unsafe_offset=_A_EVENT_TIMES], q[unsafe_offset=_I_EVENT_TIMES], where, own.resets)
        own.resets.on = True
        own.resets.steps = steps  # (the last row of z's program too: S+ = R_y S + [0 | R_q], as at a scheduled time)
        # (a recording node: the resets' rows of z, which its gradient reads. Lane w1478: of a float64 call too, in its own word:
        # optimize/stepper_answer.mojo `reset_rows[W]`, optimize/rules_sensitivity.mojo IN FLOAT64)
        own.resets.logged = q[unsafe_offset=_I_KEPT] != 0
        plans.on = True
        plans.timed = len(own.resets.times) > 0
        if ne == 0 and not plans.timed and not steps:
            raise Error("ValueError: " + where + ": reset gives the state after an event, and there is none: give events, event_times or both")
        if q[unsafe_offset=_I_RESET] != 0:
            var reset = opt_objective_record(q[unsafe_offset=_I_RESET], where,
                                             String("reset must be a mojolearn.optimize.UserObjective over a saved mojolearn.ops program"))
            var lines = reset_rows_of(reset, n, numbers, ne, len(own.resets.times), where, steps)
            own.resets.program = reset_record(record, events, reset, n, numbers, of_y0, of_args, ne, lines, where, of_t0).lowered(List[Int](), own.resets.wide)
        if ne > 0 and q[unsafe_offset=_I_RESET] != 0:
            plans.speeds = event_speed_record(record, events, n, numbers, columns).lowered(List[Int](), plans.speeds_wide)
        plans.rate = event_record(record, n, columns).lowered(List[Int](), plans.rate_wide)
    # S(t0) by rows, [I | 0], the same for every state; the derivative in t0 starts at each state's own
    var lent = ivp_lent_bits(q, I_DTYPE, I_DTYPE + 3)
    var y0_there = lent & IVP_LENT_Y0 != 0
    var rest = wide - n
    var tail = List[Scalar[W]](length=(states if of_t0 else 1) * rest, fill=oint[W](0))
    if of_y0:
        for i in range(n):  # admission: the identity
            tail[i * columns + i] = oint[W](1)
    if of_t0:
        # the derivative in t0 starts at -f(t0, y0): a solution that starts a moment later lacks that moment's step (one column: a number a value)
        var rate = _rates_at_start[W](record, a, states, n, numbers, lent, where)
        for e in range(states * n):  # admission: the starts of the one column
            tail[e] = _less(rate[e])
    var start = List[Scalar[W]]()
    if not y0_there:
        start.reserve(states * wide)
        var given = stepper_words[W](a[unsafe_offset=0])
        for b in range(states):  # admission: the states' rows
            for i in range(n):  # admission: y0
                start.append(given[unsafe_offset=b * n + i])
            for e in range(rest):  # admission: S(t0)
                start.append(tail[(b * rest if of_t0 else 0) + e])
    var held = StepperHeld[W](lent != 0)
    var start_at = Int(start.unsafe_ptr())
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if y0_there:
            var ctx = _opt_ctx()
            var sent = _up_words[W](ctx, Int(tail.unsafe_ptr()), len(tail))
            start_at = held.made.room(states * wide * StepperHeld[W].SINGLES)
            var whole = device_view[W](ctx, start_at, states * wide)
            var given = device_view[W](ctx, a[unsafe_offset=0], states * n)
            ctx.enqueue_function[sensitivity_start_kernel[W]](
                given.unsafe_ptr(), sent.unsafe_ptr(), whole.unsafe_ptr(), Int64(n), Int64(rest), Int64(1 if of_t0 else 0), Int64(states * wide),
                grid_dim=(ceildiv(states * wide, _TPB), 1, 1), block_dim=(_TPB, 1, 1))
            ctx.synchronize()
            _ = sent^  # read to the wait
            _ = whole^
            _ = given^
    _ = len(tail)
    # solve_ivp's request, of the longer state
    var addresses = List[Int](capacity=_ADDRESSES)
    for k in range(_ADDRESSES):  # small-loop(the request's addresses)
        addresses.append(a[unsafe_offset=k])
    addresses[0] = start_at
    var ints = List[Int](capacity=_INTS)
    for k in range(_INTS):  # small-loop(the request's integers)
        ints.append(q[unsafe_offset=k])
    ints[8 + len(y_shape) - 1] = wide  # (the last extent of y0)
    ints[74] = 0
    ints[75] = 0
    var notices = List[String]()
    var plan = ivp_plan_of[W](f5_ints(Int(addresses.unsafe_ptr())), f5_ints(Int(ints.unsafe_ptr())), f, where, String("fun"), False, own, String(""),
                              notices, own_fun, own_events, lent)
    var fields = stepper_answer(plan, start_at, start_at, a[unsafe_offset=2], table, False, False, held)
    _ = len(start)  # (read through their addresses by the integration)
    _ = len(addresses)
    _ = len(ints)
    if is_batch:
        _cut_batch[W](fields, states, n, columns, f5_count(opt_shape(q, 2)))
    else:
        _cut[W](fields, n, columns)
    var kinds = ne + (1 if plans.timed else 0)
    if kinds > 0:
        event_answers[W](fields, event_slopes, slopes_exact, kinds, states, is_batch, n, columns, a[unsafe_offset=3], numbers, lent & IVP_LENT_ARGS != 0,
                         plans, where)
    _ = len(places)  # (read through their addresses to here)
    _ = y0_words^
    _ = args_words^
    if len(notices) > 0:
        result_notices_append(fields, notices, List[Int](length=len(notices), fill=MEMBER_NOTICE_CATEGORY_USER))
    f5_mint(fields^, result)


def _rates_at_start[W: DType](record: UmRecord, a: F5IntPtr, states: Int, n: Int, numbers: Int, lent: Int, where: String) raises -> List[Scalar[W]]:
    """f(t0, y0_b, args), n values a state, evaluated where the column runs (optimize/sensitivity_events.mojo `plan_at_rows`): what the derivative in t0
    starts at, less its sign. A y0 that was lent on a device comes home for it, once, counted (core/device_lent.mojo `lent_home`). Once a call that asks
    wrt='t0'; no other call reaches it."""
    var rounded = ProgramLiterals()
    var plan = record.lowered(List[Int](), rounded)
    if um_plan_header(plan, UH_D) != 1 + n + numbers or um_plan_header(plan, UH_OUTN) != n:
        raise Error("ValueError: " + where + ": the program of fun takes t, y and args and answers the " + String(n) + " values of dy/dt; it takes or "
                    + "answers other counts")
    var t0 = oword[W](f5_floats(a[unsafe_offset=1])[unsafe_offset=0])
    var home = lent_home[W](a[unsafe_offset=0], states * n) if lent & IVP_LENT_Y0 != 0 else List[Scalar[W]]()
    var rows = List[Scalar[W]](capacity=states * (1 + n))
    for b in range(states):  # admission: a row a state
        rows.append(t0)
        for i in range(n):  # admission: y0
            rows.append(home[b * n + i] if len(home) > 0 else stepper_words[W](a[unsafe_offset=0])[unsafe_offset=b * n + i])
    return plan_at_rows[W](plan, rounded, rows, 1 + n, a[unsafe_offset=3], numbers, lent & IVP_LENT_ARGS != 0)


@always_inline
def _less[W: DType, //](x: Scalar[W]) -> Scalar[W]:
    """0 - x, a start of the derivative in t0. In float32 the plain difference, which flushes nothing (pkpd/width_steps.mojo `os` would)."""
    comptime if W == DType.uint64:
        return os(oint[W](0), x)
    else:
        return rebind[Scalar[W]](Float32(0) - rebind[Float32](x))


def _taken(mut fields: List[ResultArray], mut at: Int) raises -> ResultArray:
    """The states' field, taken out of `fields`, where it stood in `at`."""
    at = 0
    while fields[at].name != "y":  # small-loop(the answer's fields)
        at += 1
    return fields.pop(at)


def _cut[W: DType](mut fields: List[ResultArray], n: Int, columns: Int) raises:
    """The states' field (N, m) as `y` and `dy` in its place (module note)."""
    comptime EACH = stepper_bytes[W]()
    var at = 0
    var states = _taken(fields, at)
    var m = max(states.cols, 0)  # (no time was reached: no column)
    var y_shape: List[Int] = [n, m]
    var dy_shape: List[Int] = [n, columns, m]
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if states.on_device():
            var ctx = _opt_ctx()
            var made = LentAnswers(True)
            var y_at = made.make(String("y"), stepper_dtype[W](), y_shape, EACH * n * m, at)
            var dy_at = made.make(String("dy"), stepper_dtype[W](), dy_shape, EACH * n * columns * m, at)
            var first = device_view[W](ctx, states.device_word(0), n * m)
            var rest = device_view[W](ctx, states.device_word(0) + EACH * n * m, n * columns * m)
            var y = device_view[W](ctx, y_at, n * m)
            var dy = device_view[W](ctx, dy_at, n * columns * m)
            ctx.enqueue_copy(dst_buf=y, src_buf=first)
            ctx.enqueue_copy(dst_buf=dy, src_buf=rest)
            ctx.synchronize()
            _ = first^  # views, to the wait
            _ = rest^
            _ = y^
            _ = dy^
            made.give_into(fields)
            result_field_free(states)
            return
    _parted_home[W](fields, at, states, y_shape, dy_shape, 1, n * m, n * columns * m)


def _cut_batch[W: DType](mut fields: List[ResultArray], count: Int, n: Int, columns: Int, m: Int) raises:
    """The states' field (B, N, m) as `y`, (B, n, m), and `dy`, (B, n, K, m), in its place."""
    comptime EACH = stepper_bytes[W]()
    var at = 0
    var states = _taken(fields, at)
    var y_shape: List[Int] = [count, n, m]
    var dy_shape: List[Int] = [count, n, columns, m]
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if states.on_device():
            var words = count * n * (1 + columns) * m
            var ctx = _opt_ctx()
            var made = LentAnswers(True)
            var y_at = made.make(String("y"), stepper_dtype[W](), y_shape, EACH * count * n * m, at)
            var dy_at = made.make(String("dy"), stepper_dtype[W](), dy_shape, EACH * count * n * columns * m, at)
            var whole = device_view[W](ctx, states.device_word(0), words)
            var y = device_view[W](ctx, y_at, count * n * m)
            var dy = device_view[W](ctx, dy_at, count * n * columns * m)
            ctx.enqueue_function[sensitivity_cut_kernel[W]](
                whole.unsafe_ptr(), y.unsafe_ptr(), dy.unsafe_ptr(), Int64(n * m), Int64(n * columns * m), Int64(words),
                grid_dim=(ceildiv(words, _TPB), 1, 1), block_dim=(_TPB, 1, 1))
            ctx.synchronize()
            _ = whole^  # views, to the wait
            _ = y^
            _ = dy^
            made.give_into(fields)
            result_field_free(states)
            return
    _parted_home[W](fields, at, states, y_shape, dy_shape, count, n * m, n * columns * m)


def _parted_home[W: DType](mut fields: List[ResultArray], at: Int, states: ResultArray, y_shape: List[Int], dy_shape: List[Int], count: Int, first: Int,
                           behind: Int) raises:
    """Of `count` blocks of `first` and `behind` numbers the fields `y` and `dy`, where the states' field is the host's."""
    var y = f5_field(String("y"), stepper_dtype[W](), y_shape, False)
    var dy = f5_field(String("dy"), stepper_dtype[W](), dy_shape, False)
    var source = stepper_words[W](f5_addr(states))
    var y_to = stepper_words[W](f5_addr(y))
    var dy_to = stepper_words[W](f5_addr(dy))
    for b in range(count):  # PACK: a state
        var block = b * (first + behind)
        for k in range(first):  # PACK: its values
            y_to[unsafe_offset=b * first + k] = source[unsafe_offset=block + k]
        for k in range(behind):  # PACK: their derivatives
            dy_to[unsafe_offset=b * behind + k] = source[unsafe_offset=block + first + k]
    _ = len(states.data)  # read through its address above
    fields.insert(at, dy^)
    fields.insert(at, y^)
