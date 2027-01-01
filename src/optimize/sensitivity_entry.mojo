# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""integrate.forward_sensitivity BEHIND THE C INTERFACE (operation 23 of the optimize family's function entry): the solution of an initial value problem
and its derivative in y0 and in args, integrated together. ONE call of solve_ivp's own body (optimize/ivp_fn_entry.mojo `ivp_plan_of`,
optimize/stepper_answer.mojo) over the program of both (optimize/sensitivity_program.mojo): every step's error is the error of all N values, so the
derivative is controlled as the solution is.

THE REQUEST is solve_ivp's, without its jac and its adjoint: int 71 is which numbers the derivative is in (0 y0 and args, 1 y0, 2 args).
THE ANSWER: solve_ivp's fields, the (N, m) states cut into `y` (n, m), its first rows, and `dy` (n, K, m), the rest: both lie in order, two copies.
With events the integration finds them in z's first n values, and optimize/sensitivity_events.mojo makes their fields.

A CALL THAT WAS LENT AN ARRAY reads it where it lies and leaves y and dy there: y0 is copied before [I | 0], which goes up with the program.

CARE: once a call. State: none. Unsafe memory operations: none but the family's typed views of lent addresses."""
from autograd.program_literals import ProgramLiterals
from core.device_lent import LentAnswers, device_view, lent_home
from core.fn_f5_shared import (
    F5FloatPtr, F5IntPtr, f5_addr, f5_count, f5_field, f5_floats, f5_ints, f5_mint, f5_shape_text, f5_singles,
)
from core.member_dtypes import MEMBER_F32
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_USER
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.native_descriptor_abi import NativeDescriptorCall
from core.result_array import ResultArray, result_notices_append
from core.result_store import result_field_free
from optimize.asked_programs import GivenProgram
from optimize.device import _opt_ctx, _up
from optimize.fn_shared import opt_objective_record, opt_shape
from optimize.ivp_fn_entry import IVP_LENT_ARGS, IVP_LENT_Y0, ivp_lent_bits, ivp_plan_of
from optimize.ivp_lent import IvpHeld
from optimize.lent_parts import I_DTYPE
from optimize.lsoda_table import LsodaOptions
from optimize.sensitivity_events import event_answers
from optimize.sensitivity_program import event_record, event_slopes_record, event_values, sensitivity_record
from optimize.stepper_answer import stepper_answer
from optimize.stiff_call import stiff_named, stiff_slopes_run  # lane S11
from usermodel.arith import ufp
from usermodel.eval import um_outputs, um_scratch_words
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


def sensitivity_run(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, table: NativeDescriptorCall, result: Int) raises:
    """`integrate.forward_sensitivity` (module note)."""
    var where = String(_WHERE)
    if a[unsafe_offset=0] == 0 or a[unsafe_offset=1] == 0:
        raise Error("TypeError: " + where + ": t_span and y0 are required")
    var y_shape = opt_shape(q, 0)
    if len(y_shape) != 1 or y_shape[0] < 1:
        raise Error("ValueError: " + where + ": y0 is one initial state, (n,); got shape " + f5_shape_text(y_shape))
    if q[unsafe_offset=_I_FUN] == 0:
        raise Error("TypeError: " + where + ": no function: give fun, a mojolearn.optimize.UserObjective over a saved mojolearn.ops program of t "
                    + "and y that answers dy/dt")
    var n = y_shape[0]
    var numbers = f5_count(opt_shape(q, 3)) if a[unsafe_offset=3] != 0 else 0
    var wrt = q[unsafe_offset=_I_WRT]
    if wrt == 2 and numbers == 0:
        raise Error("ValueError: " + where + ": wrt is 'args', and the call has none")
    var of_t0 = wrt == _WRT_T0
    var of_y0 = wrt != 2 and not of_t0
    var of_args = wrt != 1 and not of_t0 and numbers > 0
    if a[unsafe_offset=_A_SPARSITY] != 0 or stiff_named(a, q, f):  # lane S11: the derivatives beside one large state (optimize/stiff_call.mojo), no joined program
        if of_t0:
            raise Error("ValueError: " + where + ": wrt='t0' is answered by the dense steps alone: give neither linear, jac_sparsity, linear_solver "
                        + "nor preconditioner")
        stiff_slopes_run(a, q, f, of_y0, of_args, (n if of_y0 else 0) + (numbers if of_args else 0), result)
        return
    var record = opt_objective_record(q[unsafe_offset=_I_FUN], where,
                                      String("fun must be a mojolearn.optimize.UserObjective over a saved mojolearn.ops program"))
    var joined = sensitivity_record(record, n, numbers, of_y0, of_args, where, of_t0)
    var rounded = ProgramLiterals()
    var own_fun = GivenProgram(q[unsafe_offset=_I_FUN], joined.lowered(List[Int](), rounded))
    var columns = (n if of_y0 else 0) + (numbers if of_args else 0) + (1 if of_t0 else 0)
    var wide = n * (1 + columns)
    # the events' program of z, and the one of their derivatives
    var ne = 0
    var own_events = GivenProgram(0)
    var event_slopes = List[Float32]()
    if q[unsafe_offset=_I_EVENTS] != 0:
        var events = opt_objective_record(q[unsafe_offset=_I_EVENTS], where,
                                          String("events must be a mojolearn.optimize.UserObjective over one saved mojolearn.ops program"))
        ne = event_values(events, n, numbers, where)
        event_slopes = event_slopes_record(record, events, n, numbers, of_y0, of_args, where, of_t0).lowered(List[Int](), rounded)
        own_events = GivenProgram(q[unsafe_offset=_I_EVENTS], event_record(events, n, columns).lowered(List[Int](), rounded))
    # the start, [y0 | I | 0]
    var lent = ivp_lent_bits(q, I_DTYPE, I_DTYPE + 3)
    var y0_there = lent & IVP_LENT_Y0 != 0
    var start = List[Float32](length=wide, fill=Float32(0))
    if of_y0:
        for i in range(n):  # admission: the identity
            start[n + i * columns + i] = Float32(1)
    if not y0_there:
        for i in range(n):  # admission: y0
            start[i] = f5_singles(a[unsafe_offset=0])[unsafe_offset=i]
    if of_t0:
        # the derivative in t0 starts at -f(t0, y0): a solution that starts a moment later lacks that moment's step
        var rate = _rate_at_start(record, a, n, numbers, lent, where)
        for i in range(n):  # admission: the start of the last column
            start[n + i * columns + columns - 1] = Float32(0) - rate[i]
    var held = IvpHeld(lent != 0)
    var start_at = Int(start.unsafe_ptr())
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if y0_there:
            var ctx = _opt_ctx()
            var sent = _up(ctx, start_at, wide)
            start_at = held.made.room(wide)
            var whole = device_view[DType.float32](ctx, start_at, wide)
            ctx.enqueue_copy(dst_buf=whole, src_buf=sent)
            var head = device_view[DType.float32](ctx, start_at, n)
            var given = device_view[DType.float32](ctx, a[unsafe_offset=0], n)
            ctx.enqueue_copy(dst_buf=head, src_buf=given)
            ctx.synchronize()
            _ = sent^  # read to the wait
            _ = whole^
            _ = head^
            _ = given^
    # solve_ivp's request, of the longer state
    var addresses = List[Int](capacity=_ADDRESSES)
    for k in range(_ADDRESSES):  # small-loop(the request's addresses)
        addresses.append(a[unsafe_offset=k])
    addresses[0] = start_at
    var ints = List[Int](capacity=_INTS)
    for k in range(_INTS):  # small-loop(the request's integers)
        ints.append(q[unsafe_offset=k])
    ints[8] = wide
    ints[74] = 0
    ints[75] = 0
    var notices = List[String]()
    var own = LsodaOptions()
    var plan = ivp_plan_of(f5_ints(Int(addresses.unsafe_ptr())), f5_ints(Int(ints.unsafe_ptr())), f, where, String("fun"), False, own, String(""),
                           notices, own_fun, own_events, lent)
    var fields = stepper_answer(plan, start_at, start_at, a[unsafe_offset=2], table, False, False, held)
    _ = len(start)  # (read through their addresses by the integration)
    _ = len(addresses)
    _ = len(ints)
    _cut(fields, n, columns)
    if ne > 0:
        event_answers(fields, event_slopes, ne, n, columns, a[unsafe_offset=3], numbers, lent & IVP_LENT_ARGS != 0)
    if len(notices) > 0:
        result_notices_append(fields, notices, List[Int](length=len(notices), fill=MEMBER_NOTICE_CATEGORY_USER))
    f5_mint(fields^, result)


def _rate_at_start(record: UmRecord, a: F5IntPtr, n: Int, numbers: Int, lent: Int, where: String) raises -> List[Float32]:
    """f(t0, y0, args), n values, by one evaluation of fun's program on the host (lane w1419): what the derivative in t0 starts at, less its sign. Of
    a y0 or args that was lent on a device the numbers come home for it, once, counted (core/device_lent.mojo `lent_home`). Once a call that asks
    wrt='t0'; no other call reaches it."""
    var rounded = ProgramLiterals()
    var plan = record.lowered(List[Int](), rounded)
    var x = List[Float32](capacity=1 + n + numbers)
    x.append(Float32(f5_floats(a[unsafe_offset=1])[unsafe_offset=0]))
    if lent & IVP_LENT_Y0 != 0:
        var home = lent_home[DType.float32](a[unsafe_offset=0], n)
        for i in range(n):  # admission: y0
            x.append(home[i])
    else:
        for i in range(n):  # admission: y0
            x.append(f5_singles(a[unsafe_offset=0])[unsafe_offset=i])
    if numbers > 0 and lent & IVP_LENT_ARGS != 0:
        var given = lent_home[DType.float32](a[unsafe_offset=3], numbers)
        for i in range(numbers):  # admission: args
            x.append(given[i])
    else:
        for i in range(numbers):  # admission: args
            x.append(f5_singles(a[unsafe_offset=3])[unsafe_offset=i])
    if um_plan_header(plan, UH_D) != len(x) or um_plan_header(plan, UH_OUTN) != n:
        raise Error("ValueError: " + where + ": the program of fun takes t, y and args and answers the " + String(n) + " values of dy/dt; it takes or "
                    + "answers other counts")
    var p = ufp(Int(plan.unsafe_ptr()))
    var scratch = List[Float32](length=um_scratch_words(p), fill=Float32(0))
    var rate = List[Float32](length=n, fill=Float32(0))
    um_outputs(p, ufp(Int(scratch.unsafe_ptr())), ufp(Int(x.unsafe_ptr())), ufp(Int(rate.unsafe_ptr())))
    _ = len(plan)  # read through their addresses above
    _ = len(scratch)
    _ = len(x)
    return rate^


def _cut(mut fields: List[ResultArray], n: Int, columns: Int) raises:
    """The states' field (N, m) as `y` and `dy` in its place (module note)."""
    var at = 0
    while fields[at].name != "y":  # small-loop(the answer's fields)
        at += 1
    var states = fields.pop(at)
    var m = max(states.cols, 0)  # (no time was reached: no column)
    var y_shape: List[Int] = [n, m]
    var dy_shape: List[Int] = [n, columns, m]
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if states.on_device():
            var ctx = _opt_ctx()
            var made = LentAnswers(True)
            var y_at = made.make(String("y"), MEMBER_F32, y_shape, 4 * n * m, at)
            var dy_at = made.make(String("dy"), MEMBER_F32, dy_shape, 4 * n * columns * m, at)
            var first = device_view[DType.float32](ctx, states.device_word(0), n * m)
            var rest = device_view[DType.float32](ctx, states.device_word(0) + 4 * n * m, n * columns * m)
            var y = device_view[DType.float32](ctx, y_at, n * m)
            var dy = device_view[DType.float32](ctx, dy_at, n * columns * m)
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
    var y = f5_field(String("y"), MEMBER_F32, y_shape, False)
    var dy = f5_field(String("dy"), MEMBER_F32, dy_shape, False)
    var source = f5_singles(f5_addr(states))
    var y_to = f5_singles(f5_addr(y))
    var dy_to = f5_singles(f5_addr(dy))
    for k in range(n * m):  # PACK: the states
        y_to[unsafe_offset=k] = source[unsafe_offset=k]
    for k in range(n * columns * m):  # PACK: their derivatives
        dy_to[unsafe_offset=k] = source[unsafe_offset=n * m + k]
    _ = len(states.data)  # read through its address above
    fields.insert(at, dy^)
    fields.insert(at, y^)
