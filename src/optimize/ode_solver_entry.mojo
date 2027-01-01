# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""scipy.integrate's solver classes, a step a call (lane w804, 2026-12-23): RK23, RK45, DOP853, Radau, BDF, LSODA and their
DenseOutput, as four functions of the optimize family's entry (operations 19 to 22). The steps are solve_ivp's own: the
family table's operation 6 (optimize/ivp_body.mojo) takes up a workspace where the last call left it, so a solver IS that
workspace, and a step is one call of at most one step (IV_STEPS 1). No second body of any method.

THE STATE a solver object holds: `words` (2, W) and `counts` (2, K, int64 to a caller, as every integer an object holds),
the float32 workspace and the int32 words of
`stepper_problem`, row 0 before the last step and row 1 now. The dense output of a step is the same step taken once more from
row 0 with the times asked for as t_eval: one step's work a call, and the numbers solve_ivp gives at those times. What no
step has written is 0, and a step that ends the integration leaves row 1 as it was: every word is the same on every column.

THE REQUEST is solve_ivp's (optimize/ivp_fn_entry.mojo: fun, args, jac, the tolerances, max_step, first_step, the method),
read by its own `ivp_plan`, with these words in place of what a solver has not:
  arrays 1  t0; 2 t_bound (one number each); 4 words; 5 counts; 6 the times asked for; 7 t_old; 12 jac_sparsity (solve_ivp's 6)
  ints  73  the status (0 running, 1 finished, -1 failed); 84, 85, 56 nfev, njev, nlu so far (56: array 6's
            extents, the times asked for, which a step has not)
        57, 58, 59  the dtype words of y0 (y), args and words, which a session may lend on the device (lane w922a); of
            ode_dense_evaluate, where those ints are the times' extents, 73, 85 and 84
        48, 49  counts' two extents, a matrix of two rows; 50, 51 jac_sparsity's
Python-free, no state. A step copies two workspaces: 4 (W + K) words beside the step's own work.

A CALL THAT WAS LENT AN ARRAY (`_start_there`, `_step_there`, `_evaluate_there`) keeps y and words on the device: the step runs
in row 1 of the words it answers, and what crosses is `counts`, the step's time and the two times of row 0. The times asked for
of a DenseOutput are put in order on the host."""
from max.gpu.host import DeviceBuffer, DeviceContext
from checks.numerics import _nd_nan
from core.device_lent import LentAnswers, device_view, publish_words, words_home
from core.device_write import on_device
from core.hostptr import f32_ptr
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from optimize.device import _opt_ctx, _up, _up_i32
from optimize.ivp_lent import ivp_order_launch
from core.fn_entry_kit import field_f64, field_i64
from core.fn_f5_shared import (
    F5IntPtr, F5FloatPtr, f5_addr, f5_count, f5_field, f5_floats, f5_ints, f5_mint, f5_singles,
)
from core.member_dtypes import MEMBER_F32, MEMBER_I64
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_USER
from core.native_descriptor_abi import NativeDescriptorCall
from core.result_array import ResultArray, result_notices_append
from optimize.fn_shared import opt_put, opt_ran_on_cpu, opt_shape
from optimize.ivp_body import _FS_LEN, _FS_T, _FS_T_OLD
from optimize.ivp_fn_entry import IVP_LENT_ARGS, IVP_LENT_Y0, _band, ivp_lent_bits, ivp_plan, ivp_structure
from optimize.stepper_answer import IvpPlan, stepper_operation
from optimize.lsoda_body import _LS_METH, _LS_NQ, _LS_NQU, ivs_layout
from optimize.lsoda_table import ADAMS_ORDERS, BDF_ORDERS, LsodaOptions
from optimize.vode_body import VO_NEWQ, VO_NQ
from optimize.words import (
    IN_LEN, IN_NFEV, IN_NJEV, IN_NLU, IN_ORDER, IN_STATE, IN_STEPS, IN_TIMES, IV_COUNT, IV_METHOD, IV_NT, IV_RECORD,
    IV_RESUME, IV_STEPS, IV_TIMES, IVP_FAILED, IVP_FINISHED, IVP_METHOD_LSODA, IVP_METHOD_VODE,
)

comptime OPTIMIZE_FN_ODE_START = 19
comptime OPTIMIZE_FN_ODE_STEP = 20
comptime OPTIMIZE_FN_ODE_DENSE = 21
comptime OPTIMIZE_FN_ODE_EVALUATE = 22

comptime _WHERE = "mojolearn.integrate"
comptime _A_WORDS = 4
comptime _A_COUNTS = 5
comptime _A_AT = 6
comptime _A_T_OLD = 7
comptime _A_SPARSITY = 12  # Radau's and BDF's jac_sparsity (float32, on the host)
comptime _I_SPARSITY_ROWS = 50  # and its two extents, behind counts' own two (48, 49): no other word of any of the four requests is free
comptime _I_STATUS = 73
comptime _I_METHOD = 79
comptime _I_NFEV = 84
comptime _I_NJEV = 85
comptime _I_NLU = 56
comptime _I_Y_DTYPE = 57
comptime _I_ARGS_DTYPE = 58
comptime _I_WORDS_DTYPE = 59
comptime _I_AT_Y_DTYPE = 73  # ode_dense_evaluate's, which has no status and no counts so far
comptime _I_AT_ARGS_DTYPE = 85
comptime _I_AT_WORDS_DTYPE = 84
#: `_solver_lent`'s bit beside IVP_LENT_*: words lie on the device
comptime _LENT_WORDS = 4
comptime _F_MIN_STEP = 6
comptime _ADDRESSES = 16
comptime _INTS = 86


def _one(a: F5IntPtr, q: F5IntPtr, k: Int, name: String) raises -> Float64:
    """Array k's one number."""
    if a[unsafe_offset=k] == 0 or f5_count(opt_shape(q, k)) != 1:
        raise Error("TypeError: " + String(_WHERE) + ": " + name + " must be one real number")
    return f5_floats(a[unsafe_offset=k])[unsafe_offset=0]


def _time(name: String, value: Float64) -> ResultArray:
    return field_f64(name, value)


def _solver_lent(q: F5IntPtr, y: Int, args: Int, words: Int) -> Int:
    """Which of a call's arrays lie on the device, by the ints that hold their dtype words: IVP_LENT_* and _LENT_WORDS."""
    return ivp_lent_bits(q, y, args) | (_LENT_WORDS if on_device(q[unsafe_offset=words]) else 0)


def _solver_plan(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, mut notices: List[String], lent: Int) raises -> IvpPlan:
    """solve_ivp's reading of the same call over (t0, t_bound), without events or t_eval; `lent`: `_solver_lent`'s."""
    if len(opt_shape(q, 0)) != 1:
        raise Error("ValueError: `y0` must be 1-dimensional.")
    var span: List[Float64] = [_one(a, q, 1, "t0"), _one(a, q, 2, "t_bound")]
    var addresses = List[Int](length=_ADDRESSES, fill=0)
    addresses[0] = a[unsafe_offset=0]
    addresses[1] = Int(span.unsafe_ptr())
    addresses[3] = a[unsafe_offset=3]
    for k in range(8, 11):  # small-loop(the tolerances and the Jacobian's matrix)
        addresses[k] = a[unsafe_offset=k]
    var ints = List[Int](capacity=_INTS)
    for k in range(_INTS):  # small-loop(the request's ints)
        ints.append(q[unsafe_offset=k])
    ints[1] = 1  # t_span's shape, (2,)
    ints[16] = 2
    ints[2] = 0
    ints[_I_STATUS] = 0  # solve_ivp's events
    var own = LsodaOptions()
    if a[unsafe_offset=_A_SPARSITY] != 0:
        own.structure = ivp_structure(a[unsafe_offset=_A_SPARSITY], q[unsafe_offset=_I_SPARSITY_ROWS], q[unsafe_offset=_I_SPARSITY_ROWS + 1],
                                      opt_shape(q, 0)[0])
    var given = String("")
    if q[unsafe_offset=_I_METHOD] == IVP_METHOD_LSODA:  # (the other classes have no such words)
        _band(f, own, "lband", "uband", String(_WHERE), given)
        if not (f[unsafe_offset=_F_MIN_STEP] >= 0.0):
            raise Error("ValueError: `min_step` must be nonnegative.")
        own.min_step = f[unsafe_offset=_F_MIN_STEP]
    var own_a: F5IntPtr = addresses.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    var own_q: F5IntPtr = ints.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    var plan = ivp_plan(own_a, own_q, f, String(_WHERE), "fun", False, own, String(""), notices,
                        lent & (IVP_LENT_Y0 | IVP_LENT_ARGS))
    _ = len(span) + len(addresses) + len(ints)  # read through the addresses above
    return plan^


def _launch(table: NativeDescriptorCall, mut plan: IvpPlan, y: Int, mut words: List[Float32], mut counts: List[Int32],
            mut at_times: List[Float32], steps: Int, resume: Bool, held: Int = 0) raises -> List[Float32]:
    """At most `steps` steps from the workspace; answers the record, [t, y] a step. `held`: the device words the workspace
    is in instead (`plan.lend` has said so), which `words` then says nothing of."""
    var record = List[Float32](length=max(steps * (1 + plan.n), 1), fill=Float32(0))
    _steps(table, plan, y, Int(at_times.unsafe_ptr()), Int(record.unsafe_ptr()),
           held if held != 0 else Int(words.unsafe_ptr()), counts, steps, resume)
    _ = len(at_times) + len(words)
    return record^


def _steps(table: NativeDescriptorCall, mut plan: IvpPlan, y: Int, states_at: Int, record_at: Int, words_at: Int,
           mut counts: List[Int32], steps: Int, resume: Bool) raises:
    """The family table's operation over one state, its words where the addresses say (`plan.lend`: on the device)."""
    plan.p[IV_STEPS] = steps
    plan.p[IV_RECORD] = 1  # a full record is what ends the call after its step
    plan.p[IV_RESUME] = 1 if resume else 0
    plan.p[IV_COUNT] = 1
    stepper_operation(table, [y, Int(plan.c.unsafe_ptr()), states_at, record_at, words_at, Int(counts.unsafe_ptr())], plan)
    _ = len(plan.c) + len(counts)


def _orders_held(plan: IvpPlan, words: List[Float32]) -> Bool:
    """Whether the orders among one state's words (`plan.words` of them) are some that a start or a step leaves: LSODA and VODE
    index their coefficients and the history's rows by them, and a caller holds the words between two calls. The other methods
    have none there (BDF's is among the counts). A few compares, once a call that is given such words on the host; the steps
    test nothing."""
    var method = plan.p[IV_METHOD]
    if method != IVP_METHOD_LSODA and method != IVP_METHOD_VODE:
        return True
    var at = ivs_layout[IVP_METHOD_LSODA](plan.n, _FS_LEN, IN_LEN, Float32(0), Float32(0), Float32(0)).rr
    var top = Float32(ADAMS_ORDERS)
    if method == IVP_METHOD_VODE:  # the order, and that of the next step
        return (words[at + VO_NQ] >= Float32(1) and words[at + VO_NQ] <= top
                and words[at + VO_NEWQ] >= Float32(1) and words[at + VO_NEWQ] <= top)
    # LSODA: the method (1 Adams, 2 BDF), its order, and the last step's (0 before the first step)
    var bdf = words[at + _LS_METH] == Float32(2)
    return ((bdf or words[at + _LS_METH] == Float32(1))
            and words[at + _LS_NQ] >= Float32(1) and words[at + _LS_NQ] <= (Float32(BDF_ORDERS) if bdf else top)
            and words[at + _LS_NQU] >= Float32(0) and words[at + _LS_NQU] <= top)


def _held(a: F5IntPtr, q: F5IntPtr, plan: IvpPlan, second: Bool, mut words: List[Float32], mut counts: List[Int32]) raises:
    """One row of the state the call gives: before the last step, or (second) now. `words` is empty before."""
    _held_counts(a, q, plan, second, counts)
    words.extend(Span(unsafe_ptr=f5_singles(a[unsafe_offset=_A_WORDS]).unsafe_offset(plan.words if second else 0), length=plan.words))
    if not _orders_held(plan, words):
        raise Error("ValueError: " + String(_WHERE) + ": words hold an order that no solver leaves")


def _held_counts(a: F5IntPtr, q: F5IntPtr, plan: IvpPlan, second: Bool, mut counts: List[Int32]) raises:
    """The state's integers of that row, after the check of both arrays' sizes."""
    var words_shape = opt_shape(q, _A_WORDS)
    var counts_shape = opt_shape(q, _A_COUNTS)
    if (a[unsafe_offset=_A_WORDS] == 0 or a[unsafe_offset=_A_COUNTS] == 0 or f5_count(words_shape) != 2 * plan.words
            or f5_count(counts_shape) != 2 * plan.ints):
        raise Error("ValueError: " + String(_WHERE) + ": words and counts are not the state of a solver of this fun and method")
    var held = f5_ints(a[unsafe_offset=_A_COUNTS]).unsafe_offset(plan.ints if second else 0)  # (int64 to a caller, lane w809: the module note)
    for k in range(plan.ints):  # small-loop(a dozen ints and an implicit method's pivots)
        if held[unsafe_offset=k] < Int(Int32.MIN) or held[unsafe_offset=k] > Int(Int32.MAX):
            raise Error("ValueError: " + String(_WHERE) + ": counts are not the state of a solver of this fun and method")
        counts.append(Int32(held[unsafe_offset=k]))
    # the two of them that the integration goes on from as indices: BDF's order into its rows of differences (1 in the state of
    # a method without one), and the times answered, none in the state between two calls
    if held[unsafe_offset=IN_ORDER] < 1 or held[unsafe_offset=IN_ORDER] > BDF_ORDERS or held[unsafe_offset=IN_TIMES] != 0:
        raise Error("ValueError: " + String(_WHERE) + ": counts hold an order or a count of times that no solver leaves")


def _answer(plan: IvpPlan, t: Float64, t_old: Float64, var y: ResultArray, status: Int, nfev: Int, njev: Int, nlu: Int,
            before: List[Float32], now: List[Float32], before_counts: List[Int32], now_counts: List[Int32],
            notices: List[String], result: Int) raises:
    """The fields a solver object holds."""
    var fields = List[ResultArray]()
    fields.append(_time("t", t))
    fields.append(y^)
    _numbers(fields, t_old, status, nfev, njev, nlu)
    var both = List[Float32](capacity=2 * plan.words)
    both.extend(Span(before))
    both.extend(Span(now))
    fields.append(opt_put("words", both, 0, [2, plan.words]))
    _last(plan, fields, before_counts, now_counts, notices)
    f5_mint(fields^, result)


def _numbers(mut fields: List[ResultArray], t_old: Float64, status: Int, nfev: Int, njev: Int, nlu: Int) raises:
    """The five numbers between a solver's y and its words."""
    fields.append(_time("t_old", t_old))
    fields.append(field_i64("status", status))
    fields.append(field_i64("nfev", nfev))
    fields.append(field_i64("njev", njev))
    fields.append(field_i64("nlu", nlu))


def _last(plan: IvpPlan, mut fields: List[ResultArray], before_counts: List[Int32], now_counts: List[Int32],
          notices: List[String]) raises:
    """The fields behind a solver's words, and the call's notices."""
    var counts = f5_field("counts", MEMBER_I64, [2, plan.ints], False)
    var at = f5_ints(f5_addr(counts))
    for k in range(plan.ints):  # small-loop(a dozen ints and an implicit method's pivots)
        at[unsafe_offset=k] = Int(before_counts[k])
        at[unsafe_offset=plan.ints + k] = Int(now_counts[k])
    fields.append(counts^)
    fields.append(field_i64("method", plan.p[IV_METHOD]))
    if len(notices) > 0:
        result_notices_append(fields, notices, List[Int](length=len(notices), fill=MEMBER_NOTICE_CATEGORY_USER))


# ---------------------------------------------------------------- a call that was lent an array (module note)


def _laid(ctx: DeviceContext, address: Int, there: Bool, mut dst: DeviceBuffer[DType.float32], count: Int) raises:
    """The caller's `count` words, on the device (`there`) or the host, copied to `dst`; queued."""
    if there:
        var source = device_view[DType.float32](ctx, address, count)
        ctx.enqueue_copy(dst_buf=dst, src_buf=source)
        _ = source^  # a view: the lender's words outlive the call
    else:
        ctx.enqueue_copy(dst_buf=dst, src_ptr=f32_ptr(address))


struct _There(Movable):
    """The two device answers of a step or a start: y (n words) and words (2, W), at their places among the fields."""

    var made: LentAnswers
    var y: Int
    var words: Int

    def __init__(out self, plan: IvpPlan) raises:
        self.made = LentAnswers(True)
        self.y = self.made.make(String("y"), MEMBER_F32, [plan.n], 4 * plan.n, 1)
        self.words = self.made.make(String("words"), MEMBER_F32, [2, plan.words], 8 * plan.words, 6)

    def mint(mut self, ctx: DeviceContext, plan: IvpPlan, t: Float64, t_old: Float64, status: Int, nfev: Int, njev: Int,
             nlu: Int, before_counts: List[Int32], now_counts: List[Int32], notices: List[String], result: Int) raises:
        """The fields a solver object holds (`_answer`), its two arrays on the device; the queue's one last wait."""
        publish_words(ctx, self.y, plan.n, MEMBER_F32)
        publish_words(ctx, self.words, 2 * plan.words, MEMBER_F32)
        ctx.synchronize()
        var fields = List[ResultArray]()
        fields.append(_time("t", t))
        _numbers(fields, t_old, status, nfev, njev, nlu)
        _last(plan, fields, before_counts, now_counts, List[String]())
        self.made.give_into(fields)
        if len(notices) > 0:
            result_notices_append(fields, notices, List[Int](length=len(notices), fill=MEMBER_NOTICE_CATEGORY_USER))
        f5_mint(fields^, result)


def _start_there(a: F5IntPtr, table: NativeDescriptorCall, mut plan: IvpPlan, notices: List[String], result: Int) raises:
    """`ode_solver_start` in the words it answers: row 0 by the operation, row 1 a copy of it."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
    else:
        var ctx = _opt_ctx()
        var made = _There(plan)
        var y = device_view[DType.float32](ctx, made.y, plan.n)
        _laid(ctx, a[unsafe_offset=0], plan.y0_there, y, plan.n)
        var counts = List[Int32](length=plan.ints, fill=Int32(0))
        var none = List[Float32](length=1, fill=Float32(0))
        plan.lend(1 << 4, 0)
        _steps(table, plan, a[unsafe_offset=0], Int(none.unsafe_ptr()), Int(none.unsafe_ptr()), made.words, counts, 0, False)
        _ = len(none)
        var before = device_view[DType.float32](ctx, made.words, plan.words)
        var now = device_view[DType.float32](ctx, made.words + 4 * plan.words, plan.words)
        ctx.enqueue_copy(dst_buf=now, src_buf=before)
        made.mint(ctx, plan, plan.clock.t0, Float64(_nd_nan()), 0, Int(counts[IN_NFEV]), Int(counts[IN_NJEV]),
                  Int(counts[IN_NLU]), counts, counts, notices, result)
        _ = y^  # views of the answers' own words, named after the wait
        _ = before^
        _ = now^


def _step_there(a: F5IntPtr, table: NativeDescriptorCall, mut plan: IvpPlan, lent: Int, before_counts: List[Int32],
                result: Int) raises:
    """`ode_solver_step` in the words it answers: row 0 the state given, row 1 a copy that the step is taken in."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
    else:
        var ctx = _opt_ctx()
        var made = _There(plan)
        var now_at = made.words + 4 * plan.words
        var before = device_view[DType.float32](ctx, made.words, plan.words)
        var now = device_view[DType.float32](ctx, now_at, plan.words)
        _laid(ctx, a[unsafe_offset=_A_WORDS] + 4 * plan.words, lent & _LENT_WORDS != 0, before, plan.words)
        ctx.enqueue_copy(dst_buf=now, src_buf=before)
        var counts = before_counts.copy()
        var none = List[Float32](length=1, fill=Float32(0))
        var record = made.made.room(1 + plan.n)
        plan.lend(1 << 3 | 1 << 4, 0)
        _steps(table, plan, a[unsafe_offset=0], Int(none.unsafe_ptr()), record, now_at, counts, 1, True)
        _ = len(none)
        var state = Int(counts[IN_STATE])
        var status = 1 if state == IVP_FINISHED else (-1 if state == IVP_FAILED else 0)
        var nfev = Int(counts[IN_NFEV])
        var njev = Int(counts[IN_NJEV])
        var nlu = Int(counts[IN_NLU])
        if status != 0:  # (as `ode_solver_step`: row 1 is then row 0)
            ctx.enqueue_copy(dst_buf=now, src_buf=before)
            counts = before_counts.copy()
        # the last step's two times, and the step's own, behind one wait (a read, and a wait, each before; a step that failed
        # wrote no record, whose word is then not read)
        var last = List[Float32](length=_FS_LEN, fill=Float32(0))
        var took = List[Float32](length=1, fill=Float32(0))
        var last_there = device_view[DType.float32](ctx, made.words, _FS_LEN)
        var took_there = device_view[DType.float32](ctx, record, 1)
        ctx.enqueue_copy(dst_ptr=last.unsafe_ptr(), src_buf=last_there)
        ctx.enqueue_copy(dst_ptr=took.unsafe_ptr(), src_buf=took_there)
        ctx.synchronize()
        _ = last_there^  # views of the answers' own words
        _ = took_there^
        var y = device_view[DType.float32](ctx, made.y, plan.n)
        var t: Float64
        var t_old = plan.clock.at(last[_FS_T])
        if status == -1:  # the last step stands
            t = t_old
            t_old = Float64(_nd_nan()) if last[_FS_T] == Float32(0) else plan.clock.at(last[_FS_T_OLD])
            _laid(ctx, a[unsafe_offset=0], plan.y0_there, y, plan.n)
        else:
            t = plan.clock.at(took[0])
            _laid(ctx, record + 4, True, y, plan.n)
        made.mint(ctx, plan, t, t_old, status, nfev, njev, nlu, before_counts, counts, List[String](), result)
        _ = y^  # views of the answers' own words, named after the wait
        _ = before^
        _ = now^


def _evaluate_there(a: F5IntPtr, table: NativeDescriptorCall, mut plan: IvpPlan, lent: Int, mut counts: List[Int32],
                    order: List[Int], latest: Float32, asked: Float64, shape: List[Int],
                    mut fields: List[ResultArray]) raises:
    """`ode_dense_evaluate`'s y, on the device: the step taken once more in a copy of row 0. `latest`: the last time asked for
    as the solver keeps it, `asked` as the caller gave it."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
    else:
        var ctx = _opt_ctx()
        var n = plan.n
        var m = len(order)
        var made = LentAnswers(True)
        var words_at = made.room(plan.words)
        var words = device_view[DType.float32](ctx, words_at, plan.words)
        _laid(ctx, a[unsafe_offset=_A_WORDS], lent & _LENT_WORDS != 0, words, plan.words)
        var states_at = made.room(m * n)
        var record = made.room(1 + n)
        plan.lend(1 << 2 | 1 << 3 | 1 << 4, 0)
        _steps(table, plan, a[unsafe_offset=0], states_at, record, words_at, counts, 1, True)
        if Int(counts[IN_STEPS]) < 1 or not (latest <= words_home(record, 1)[0]):
            raise _outside(asked)
        var places = List[Int32](capacity=m)
        for k in range(m):  # admission: the times
            places.append(Int32(order[k]))
        var held = _up_i32(ctx, places)
        var states = device_view[DType.float32](ctx, states_at, m * n)
        var address = made.make(String("y"), MEMBER_F32, shape, 4 * m * n, 0)
        var y = device_view[DType.float32](ctx, address, m * n)
        ivp_order_launch(ctx, states, held, y, n, m)
        publish_words(ctx, address, m * n, MEMBER_F32)
        ctx.synchronize()
        made.give_into(fields)
        _ = held^  # read by the launch; the others are views
        _ = words^
        _ = states^
        _ = y^


def _outside(asked: Float64) -> Error:
    return Error("ValueError: " + String(_WHERE) + ": a DenseOutput answers between t_old and t, got " + String(asked))


def _state(name: String, address: Int, n: Int) -> ResultArray:
    """n float32 numbers at `address` as a field."""
    var field = f5_field(name, MEMBER_F32, [n], False)
    var dst = f5_singles(f5_addr(field))
    for i in range(n):  # PACK: the state
        dst[unsafe_offset=i] = f5_singles(address)[unsafe_offset=i]
    return field^


def ode_solver_start(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, table: NativeDescriptorCall, result: Int) raises:
    """A solver at (t0, y0): f there and the first step's size, as the classes' constructors compute them."""
    var notices = List[String]()
    var lent = ivp_lent_bits(q, _I_Y_DTYPE, _I_ARGS_DTYPE)
    var plan = _solver_plan(a, q, f, notices, lent)
    if lent != 0:
        _start_there(a, table, plan, notices, result)
        return
    var words = List[Float32](length=plan.words, fill=Float32(0))
    var counts = List[Int32](length=plan.ints, fill=Int32(0))
    var none = List[Float32](length=1, fill=Float32(0))
    _ = _launch(table, plan, a[unsafe_offset=0], words, counts, none, 0, False)
    _answer(plan, plan.clock.t0, Float64(_nd_nan()), _state("y", a[unsafe_offset=0], plan.n), 0, Int(counts[IN_NFEV]), Int(counts[IN_NJEV]),
            Int(counts[IN_NLU]), words, words, counts, counts, notices, result)


def ode_solver_step(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, table: NativeDescriptorCall, result: Int) raises:
    """scipy's `OdeSolver.step`."""
    if q[unsafe_offset=_I_STATUS] != 0:
        raise Error("RuntimeError: Attempt to step on a failed or finished solver.")
    var notices = List[String]()
    var lent = _solver_lent(q, _I_Y_DTYPE, _I_ARGS_DTYPE, _I_WORDS_DTYPE)
    var plan = _solver_plan(a, q, f, notices, lent)
    notices.clear()  # (the constructor said them)
    var before = List[Float32]()
    var before_counts = List[Int32]()
    if lent != 0:
        _held_counts(a, q, plan, True, before_counts)
    else:
        _held(a, q, plan, True, before, before_counts)
    before_counts[IN_NFEV] = Int32(q[unsafe_offset=_I_NFEV])
    before_counts[IN_NJEV] = Int32(q[unsafe_offset=_I_NJEV])
    before_counts[IN_NLU] = Int32(q[unsafe_offset=_I_NLU])
    if lent != 0:
        _step_there(a, table, plan, lent, before_counts, result)
        return
    var now = before.copy()
    var counts = before_counts.copy()
    var none = List[Float32](length=1, fill=Float32(0))
    var record = _launch(table, plan, a[unsafe_offset=0], now, counts, none, 1, True)
    var state = Int(counts[IN_STATE])
    var status = 1 if state == IVP_FINISHED else (-1 if state == IVP_FAILED else 0)
    var nfev = Int(counts[IN_NFEV])
    var njev = Int(counts[IN_NJEV])
    var nlu = Int(counts[IN_NLU])
    if status != 0:  # a column gives back the workspace only of an integration that goes on (module note)
        now = before.copy()
        counts = before_counts.copy()
    if status == -1:  # the last step stands
        var t_old = Float64(_nd_nan()) if before[_FS_T] == Float32(0) else plan.clock.at(before[_FS_T_OLD])
        _answer(plan, plan.clock.at(before[_FS_T]), t_old, _state("y", a[unsafe_offset=0], plan.n), status, nfev, njev, nlu, before, now,
                before_counts, counts, notices, result)
        return
    _answer(plan, plan.clock.at(record[0]), plan.clock.at(before[_FS_T]),
            opt_put("y", record, 1, [plan.n]), status, nfev, njev, nlu, before, now, before_counts, counts,
            notices, result)


def ode_dense_output(a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    """scipy's `OdeSolver.dense_output`: the last step's two ends, where there is one."""
    var t_old = _one(a, q, 1, "t_old")
    if t_old != t_old:
        raise Error("RuntimeError: Dense output is available after a successful step was made.")
    var fields = List[ResultArray]()
    fields.append(_time("t_old", t_old))
    fields.append(_time("t", _one(a, q, 2, "t")))
    opt_ran_on_cpu(fields, "the last step's two ends are written out")
    f5_mint(fields^, result)


def ode_dense_evaluate(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, table: NativeDescriptorCall, result: Int) raises:
    """scipy's `DenseOutput.__call__` at times inside the last step: (n,) for one time, (n, m) for m."""
    var notices = List[String]()
    var lent = _solver_lent(q, _I_AT_Y_DTYPE, _I_AT_ARGS_DTYPE, _I_AT_WORDS_DTYPE)
    var plan = _solver_plan(a, q, f, notices, lent)
    var shape = opt_shape(q, _A_AT)
    if a[unsafe_offset=_A_AT] == 0 or len(shape) > 1:
        raise Error("ValueError: `t` must be a float or a 1-D array.")
    var words = List[Float32]()
    var counts = List[Int32]()
    if lent != 0:
        _held_counts(a, q, plan, False, counts)
    else:
        _held(a, q, plan, False, words, counts)
    var m = f5_count(shape)
    var n = plan.n
    var src = f5_floats(a[unsafe_offset=_A_AT])
    var start = _one(a, q, _A_T_OLD, "t_old")
    var out_shape: List[Int] = [n]
    if len(shape) == 1:
        out_shape.append(m)
    var fields = List[ResultArray]()
    if m == 0:
        fields.append(f5_field("y", MEMBER_F32, out_shape, False))
        f5_mint(fields^, result)
        return
    # the times since t0, rising: the body answers them in that order
    var order = List[Int](capacity=m)
    var times = List[Float32](capacity=m)
    for k in range(m):  # admission: the times
        var along = src[unsafe_offset=k] - plan.clock.t0 if plan.clock.tf >= plan.clock.t0 else plan.clock.t0 - src[unsafe_offset=k]
        var from_start = src[unsafe_offset=k] - start if plan.clock.tf >= plan.clock.t0 else start - src[unsafe_offset=k]
        if not (from_start >= 0.0) or not (along <= Float64(plan.clock.span)):
            raise _outside(src[unsafe_offset=k])
        times.append(Float32(along))
        var lo = 0
        var hi = k
        while lo < hi:  # small-loop(log2 m steps)
            var middle = (lo + hi) // 2
            if times[order[middle]] <= times[k]:
                lo = middle + 1
            else:
                hi = middle
        order.insert(lo, k)
    plan.p[IV_TIMES] = len(plan.c)
    for k in range(m):  # small-loop(the times)
        plan.c.append(times[order[k]])
    plan.lay()
    plan.p[IV_NT] = m
    if lent != 0:
        _evaluate_there(a, table, plan, lent, counts, order, times[order[m - 1]], src[unsafe_offset=order[m - 1]], out_shape, fields)
        f5_mint(fields^, result)
        return
    var states = List[Float32](length=m * n, fill=Float32(0))
    var record = _launch(table, plan, a[unsafe_offset=0], words, counts, states, 1, True)
    if Int(counts[IN_STEPS]) < 1 or not (times[order[m - 1]] <= record[0]):
        raise _outside(src[unsafe_offset=order[m - 1]])
    var y = List[Float32](length=m * n, fill=Float32(0))
    for k in range(m):  # PACK: the states in the caller's order, a row a component
        for i in range(n):
            y[i * m + order[k]] = states[k * n + i]
    fields.append(opt_put("y", y, 0, out_shape))
    f5_mint(fields^, result)
