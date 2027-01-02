# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""scipy.integrate's solver classes, a step a call (lane w804, 2026-12-23): RK23, RK45, DOP853, Radau, BDF, LSODA and their
DenseOutput, as four functions of the optimize family's entry (operations 19 to 22). The steps are solve_ivp's own: the
family table's operation 6 (optimize/ivp_body.mojo) takes up a workspace where the last call left it, so a solver IS that
workspace, and a step is one call of at most one step (IV_STEPS 1). No second body of any method.

THE STATE a solver object holds: `words` (2, W) and `counts` (2, K, int64 to a caller, as every integer an object holds),
the workspace, in the word of the integration, and the int32 words of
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
        52  dtype (0 None, 1 'float32', 2 'float64'): of every method but LSODA
THE WORD W of a call (lane S10b) is dtype's: float32, or a float64 as its 64 bits (optimize/ivp_body.mojo `WideStepper`): y, args and
words are read in it, and y and words answered in it (`_Given`, one copy a call of an array that came in the other width).
Python-free, no state. A step copies two workspaces: 4 (W + K) words beside the step's own work.

A CALL THAT WAS LENT AN ARRAY (`_start_there`, `_step_there`, `_evaluate_there`) keeps y and words on the device: the step runs
in row 1 of the words it answers, and what crosses is `counts`, the step's time and the two times of row 0. The times asked for
of a DenseOutput are put in order on the host."""
from max.gpu.host import DeviceBuffer, DeviceContext
from checks.numerics import _nd_nan
from core.device_lent import LentAnswers, device_view, publish_words, words_home
from core.device_write import DEVICE_ARRAY_BIT, on_device
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from optimize.device import _opt_ctx, _up_i32
from optimize.ivp_lent import StepperGiven, ivp_order_launch
from core.fn_entry_kit import field_f64, field_i64
from core.fn_f5_shared import (
    F5IntPtr, F5FloatPtr, f5_addr, f5_count, f5_field, f5_floats, f5_ints, f5_mint,
)
from core.member_dtypes import MEMBER_I64
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_USER
from core.native_descriptor_abi import NativeDescriptorCall
from core.result_array import ResultArray, result_notices_append
from core.width_words import ueq, ule
from optimize.fn_shared import opt_ran_on_cpu, opt_shape
from optimize.ivp_body import _FS_LEN, _FS_T, _FS_T_OLD
from optimize.ivp_fn_entry import IVP_LENT_ARGS, IVP_LENT_Y0, _band, ivp_lent_bits, ivp_plan, ivp_structure, ivp_word_served
from optimize.stepper_answer import IvpPlan, StepperPlan, _words_field, stepper_operation
from optimize.stepper_call import STEPPER_FLOAT64, stepper_bytes, stepper_dtype, stepper_words
from optimize.lsoda_body import _LS_METH, _LS_NQ, _LS_NQU, ivs_layout
from optimize.lsoda_table import ADAMS_ORDERS, BDF_ORDERS, LsodaOptions
from optimize.vode_body import VO_NEWQ, VO_NQ
from pkpd.width_steps import onumber, oword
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
comptime _I_SPARSITY_ROWS = 50  # and its two extents, behind counts' own two (48, 49)
comptime _I_WORD = 52  # dtype: behind those, the last free words (52 to 55) of the four requests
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


def _wide(q: F5IntPtr) raises -> Bool:
    """Whether the call asks float64, which every method but LSODA serves: one test a call."""
    if q[unsafe_offset=_I_WORD] != STEPPER_FLOAT64:
        return False
    ivp_word_served(q[unsafe_offset=_I_METHOD], String(_WHERE))
    return True


struct _Given[W: DType](Movable):
    """The addresses of a call whose y, args and words are in the word W (optimize/ivp_lent.mojo `StepperGiven`: each itself
    where it came so). The value outlives the call's last wait."""

    var y: StepperGiven[Self.W]
    var args: StepperGiven[Self.W]
    var words: StepperGiven[Self.W]
    var addresses: List[Int]

    def __init__(out self, a: F5IntPtr, q: F5IntPtr, y: Int, args: Int, words: Int) raises:
        """`y`, `args`, `words`: the ints that hold those arrays' dtype words (`words` -1: the call has none)."""
        self.y = StepperGiven[Self.W](a[unsafe_offset=0], f5_count(opt_shape(q, 0)) if a[unsafe_offset=0] != 0 else 0, q[unsafe_offset=y])
        self.args = StepperGiven[Self.W](a[unsafe_offset=3], f5_count(opt_shape(q, 3)) if a[unsafe_offset=3] != 0 else 0, q[unsafe_offset=args])
        self.addresses = List[Int](capacity=_ADDRESSES)
        for k in range(_ADDRESSES):  # small-loop(the request's addresses)
            self.addresses.append(a[unsafe_offset=k])
        if words < 0:
            self.words = StepperGiven[Self.W](0, 0, 0)
        else:
            var held = a[unsafe_offset=_A_WORDS]
            comptime if Self.W == DType.uint64:  # (a float32 solver's words are no state of a float64 one, whatever their count)
                if held != 0 and (q[unsafe_offset=words] & ~DEVICE_ARRAY_BIT) != stepper_dtype[Self.W]():
                    raise Error("ValueError: " + String(_WHERE) + ": words and counts are not the state of a solver of this fun and method"
                                + " with dtype='float64'")
            self.words = StepperGiven[Self.W](held, f5_count(opt_shape(q, _A_WORDS)) if held != 0 else 0, q[unsafe_offset=words])
        self.addresses[0] = self.y.address
        self.addresses[3] = self.args.address
        self.addresses[_A_WORDS] = self.words.address if words >= 0 else 0

    def at(self) -> F5IntPtr:
        return f5_ints(Int(self.addresses.unsafe_ptr()))


def _solver_plan[W: DType](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, mut notices: List[String], lent: Int) raises -> StepperPlan[W]:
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
    var plan = ivp_plan[W](own_a, own_q, f, String(_WHERE), "fun", False, own, String(""), notices,
                           lent & (IVP_LENT_Y0 | IVP_LENT_ARGS))
    _ = len(span) + len(addresses) + len(ints)  # read through the addresses above
    return plan^


def _launch[W: DType, //](table: NativeDescriptorCall, mut plan: StepperPlan[W], y: Int, mut words: List[Scalar[W]], mut counts: List[Int32],
                          mut at_times: List[Scalar[W]], steps: Int, resume: Bool, held: Int = 0) raises -> List[Scalar[W]]:
    """At most `steps` steps from the workspace; answers the record, [t, y] a step. `held`: the device words the workspace
    is in instead (`plan.lend` has said so), which `words` then says nothing of."""
    var record = List[Scalar[W]](length=max(steps * (1 + plan.n), 1), fill=Scalar[W](0))
    _steps(table, plan, y, Int(at_times.unsafe_ptr()), Int(record.unsafe_ptr()),
           held if held != 0 else Int(words.unsafe_ptr()), counts, steps, resume)
    _ = len(at_times) + len(words)
    return record^


def _steps[W: DType, //](table: NativeDescriptorCall, mut plan: StepperPlan[W], y: Int, states_at: Int, record_at: Int, words_at: Int,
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


def _held[W: DType, //](a: F5IntPtr, q: F5IntPtr, plan: StepperPlan[W], second: Bool, mut words: List[Scalar[W]], mut counts: List[Int32]) raises:
    """One row of the state the call gives: before the last step, or (second) now. `words` is empty before."""
    _held_counts(a, q, plan, second, counts)
    words.extend(Span(unsafe_ptr=stepper_words[W](a[unsafe_offset=_A_WORDS]).unsafe_offset(plan.words if second else 0), length=plan.words))
    comptime if W == DType.float32:  # (the two methods whose words hold orders are float32's alone: `_wide`)
        if not _orders_held(rebind[IvpPlan](plan), rebind[List[Float32]](words)):
            raise Error("ValueError: " + String(_WHERE) + ": words hold an order that no solver leaves")


def _held_counts[W: DType, //](a: F5IntPtr, q: F5IntPtr, plan: StepperPlan[W], second: Bool, mut counts: List[Int32]) raises:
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


def _answer[W: DType, //](plan: StepperPlan[W], t: Float64, t_old: Float64, var y: ResultArray, status: Int, nfev: Int, njev: Int, nlu: Int,
                          before: List[Scalar[W]], now: List[Scalar[W]], before_counts: List[Int32], now_counts: List[Int32],
                          notices: List[String], result: Int) raises:
    """The fields a solver object holds."""
    var fields = List[ResultArray]()
    fields.append(_time("t", t))
    fields.append(y^)
    _numbers(fields, t_old, status, nfev, njev, nlu)
    var both = List[Scalar[W]](capacity=2 * plan.words)
    both.extend(Span(before))
    both.extend(Span(now))
    fields.append(_words_field("words", both, [2, plan.words]))
    _last(plan, fields, before_counts, now_counts, notices)
    f5_mint(fields^, result)


def _numbers(mut fields: List[ResultArray], t_old: Float64, status: Int, nfev: Int, njev: Int, nlu: Int) raises:
    """The five numbers between a solver's y and its words."""
    fields.append(_time("t_old", t_old))
    fields.append(field_i64("status", status))
    fields.append(field_i64("nfev", nfev))
    fields.append(field_i64("njev", njev))
    fields.append(field_i64("nlu", nlu))


def _last[W: DType, //](plan: StepperPlan[W], mut fields: List[ResultArray], before_counts: List[Int32], now_counts: List[Int32],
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


def _laid[W: DType, //](ctx: DeviceContext, address: Int, there: Bool, mut dst: DeviceBuffer[W], count: Int) raises:
    """The caller's `count` words, on the device (`there`) or the host, copied to `dst`; queued."""
    if there:
        var source = device_view[W](ctx, address, count)
        ctx.enqueue_copy(dst_buf=dst, src_buf=source)
        _ = source^  # a view: the lender's words outlive the call
    else:
        ctx.enqueue_copy(dst_buf=dst, src_ptr=stepper_words[W](address))


struct _There[W: DType](Movable):
    """The two device answers of a step or a start: y (n words) and words (2, W), at their places among the fields."""

    comptime EACH = stepper_bytes[Self.W]()  # the bytes of a word

    var made: LentAnswers
    var y: Int
    var words: Int

    def __init__(out self, plan: StepperPlan[Self.W]) raises:
        self.made = LentAnswers(True)
        self.y = self.made.make(String("y"), stepper_dtype[Self.W](), [plan.n], Self.EACH * plan.n, 1)
        self.words = self.made.make(String("words"), stepper_dtype[Self.W](), [2, plan.words], 2 * Self.EACH * plan.words, 6)

    def mint(mut self, ctx: DeviceContext, plan: StepperPlan[Self.W], t: Float64, t_old: Float64, status: Int, nfev: Int, njev: Int,
             nlu: Int, before_counts: List[Int32], now_counts: List[Int32], notices: List[String], result: Int) raises:
        """The fields a solver object holds (`_answer`), its two arrays on the device; the queue's one last wait."""
        publish_words(ctx, self.y, plan.n, stepper_dtype[Self.W]())
        publish_words(ctx, self.words, 2 * plan.words, stepper_dtype[Self.W]())
        ctx.synchronize()
        var fields = List[ResultArray]()
        fields.append(_time("t", t))
        _numbers(fields, t_old, status, nfev, njev, nlu)
        _last(plan, fields, before_counts, now_counts, List[String]())
        self.made.give_into(fields)
        if len(notices) > 0:
            result_notices_append(fields, notices, List[Int](length=len(notices), fill=MEMBER_NOTICE_CATEGORY_USER))
        f5_mint(fields^, result)


def _start_there[W: DType, //](a: F5IntPtr, table: NativeDescriptorCall, mut plan: StepperPlan[W], notices: List[String], result: Int) raises:
    """`ode_solver_start` in the words it answers: row 0 by the operation, row 1 a copy of it."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
    else:
        var ctx = _opt_ctx()
        var made = _There[W](plan)
        var y = device_view[W](ctx, made.y, plan.n)
        _laid(ctx, a[unsafe_offset=0], plan.y0_there, y, plan.n)
        var counts = List[Int32](length=plan.ints, fill=Int32(0))
        var none = List[Scalar[W]](length=1, fill=Scalar[W](0))
        plan.lend(1 << 4, 0)
        _steps(table, plan, a[unsafe_offset=0], Int(none.unsafe_ptr()), Int(none.unsafe_ptr()), made.words, counts, 0, False)
        _ = len(none)
        var before = device_view[W](ctx, made.words, plan.words)
        var now = device_view[W](ctx, made.words + stepper_bytes[W]() * plan.words, plan.words)
        ctx.enqueue_copy(dst_buf=now, src_buf=before)
        made.mint(ctx, plan, plan.clock.t0, Float64(_nd_nan()), 0, Int(counts[IN_NFEV]), Int(counts[IN_NJEV]),
                  Int(counts[IN_NLU]), counts, counts, notices, result)
        _ = y^  # views of the answers' own words, named after the wait
        _ = before^
        _ = now^


def _step_there[W: DType, //](a: F5IntPtr, table: NativeDescriptorCall, mut plan: StepperPlan[W], lent: Int, before_counts: List[Int32],
                              result: Int) raises:
    """`ode_solver_step` in the words it answers: row 0 the state given, row 1 a copy that the step is taken in."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
    else:
        var ctx = _opt_ctx()
        comptime each = stepper_bytes[W]()
        var made = _There[W](plan)
        var now_at = made.words + each * plan.words
        var before = device_view[W](ctx, made.words, plan.words)
        var now = device_view[W](ctx, now_at, plan.words)
        _laid(ctx, a[unsafe_offset=_A_WORDS] + each * plan.words, lent & _LENT_WORDS != 0, before, plan.words)
        ctx.enqueue_copy(dst_buf=now, src_buf=before)
        var counts = before_counts.copy()
        var none = List[Scalar[W]](length=1, fill=Scalar[W](0))
        var record = made.made.room((1 + plan.n) * (each // 4))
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
        var last = List[Scalar[W]](length=_FS_LEN, fill=Scalar[W](0))
        var took = List[Scalar[W]](length=1, fill=Scalar[W](0))
        var last_there = device_view[W](ctx, made.words, _FS_LEN)
        var took_there = device_view[W](ctx, record, 1)
        ctx.enqueue_copy(dst_ptr=last.unsafe_ptr(), src_buf=last_there)
        ctx.enqueue_copy(dst_ptr=took.unsafe_ptr(), src_buf=took_there)
        ctx.synchronize()
        _ = last_there^  # views of the answers' own words
        _ = took_there^
        var y = device_view[W](ctx, made.y, plan.n)
        var t: Float64
        var t_old = plan.clock.at(last[_FS_T])
        if status == -1:  # the last step stands
            t = t_old
            t_old = Float64(_nd_nan()) if ueq(last[_FS_T], Scalar[W](0)) else plan.clock.at(last[_FS_T_OLD])
            _laid(ctx, a[unsafe_offset=0], plan.y0_there, y, plan.n)
        else:
            t = plan.clock.at(took[0])
            _laid(ctx, record + each, True, y, plan.n)
        made.mint(ctx, plan, t, t_old, status, nfev, njev, nlu, before_counts, counts, List[String](), result)
        _ = y^  # views of the answers' own words, named after the wait
        _ = before^
        _ = now^


def _evaluate_there[W: DType, //](a: F5IntPtr, table: NativeDescriptorCall, mut plan: StepperPlan[W], lent: Int, mut counts: List[Int32],
                                  order: List[Int], latest: Scalar[W], asked: Float64, shape: List[Int],
                                  mut fields: List[ResultArray]) raises:
    """`ode_dense_evaluate`'s y, on the device: the step taken once more in a copy of row 0. `latest`: the last time asked for
    as the solver keeps it, `asked` as the caller gave it."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
    else:
        var ctx = _opt_ctx()
        var n = plan.n
        var m = len(order)
        comptime SINGLES = stepper_bytes[W]() // 4  # the 32-bit words of a word, which `room` counts
        var made = LentAnswers(True)
        var words_at = made.room(plan.words * SINGLES)
        var words = device_view[W](ctx, words_at, plan.words)
        _laid(ctx, a[unsafe_offset=_A_WORDS], lent & _LENT_WORDS != 0, words, plan.words)
        var states_at = made.room(m * n * SINGLES)
        var record = made.room((1 + n) * SINGLES)
        plan.lend(1 << 2 | 1 << 3 | 1 << 4, 0)
        _steps(table, plan, a[unsafe_offset=0], states_at, record, words_at, counts, 1, True)
        if Int(counts[IN_STEPS]) < 1 or not ule(latest, words_home[W](record, 1)[0]):
            raise _outside(asked)
        var places = List[Int32](capacity=m)
        for k in range(m):  # admission: the times
            places.append(Int32(order[k]))
        var held = _up_i32(ctx, places)
        var states = device_view[W](ctx, states_at, m * n)
        var address = made.make(String("y"), stepper_dtype[W](), shape, stepper_bytes[W]() * m * n, 0)
        var y = device_view[W](ctx, address, m * n)
        ivp_order_launch[W](ctx, states, held, y, n, m)
        publish_words(ctx, address, m * n, stepper_dtype[W]())
        ctx.synchronize()
        made.give_into(fields)
        _ = held^  # read by the launch; the others are views
        _ = words^
        _ = states^
        _ = y^


def _outside(asked: Float64) -> Error:
    return Error("ValueError: " + String(_WHERE) + ": a DenseOutput answers between t_old and t, got " + String(asked))


def _state[W: DType](name: String, address: Int, n: Int) -> ResultArray:
    """n words at `address` as a field."""
    var field = f5_field(name, stepper_dtype[W](), [n], False)
    var dst = stepper_words[W](f5_addr(field))
    for i in range(n):  # PACK: the state
        dst[unsafe_offset=i] = stepper_words[W](address)[unsafe_offset=i]
    return field^


def ode_solver_start(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, table: NativeDescriptorCall, result: Int) raises:
    """A solver at (t0, y0): f there and the first step's size, as the classes' constructors compute them."""
    if _wide(q):
        _start_in[DType.uint64](a, q, f, table, result)
    else:
        _start_in[DType.float32](a, q, f, table, result)


def _start_in[W: DType](given: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, table: NativeDescriptorCall, result: Int) raises:
    var held = _Given[W](given, q, _I_Y_DTYPE, _I_ARGS_DTYPE, -1)
    var a = held.at()
    var notices = List[String]()
    var lent = ivp_lent_bits(q, _I_Y_DTYPE, _I_ARGS_DTYPE)
    var plan = _solver_plan[W](a, q, f, notices, lent)
    if lent != 0:
        _start_there(a, table, plan, notices, result)
    else:
        var words = List[Scalar[W]](length=plan.words, fill=Scalar[W](0))
        var counts = List[Int32](length=plan.ints, fill=Int32(0))
        var none = List[Scalar[W]](length=1, fill=Scalar[W](0))
        _ = _launch(table, plan, a[unsafe_offset=0], words, counts, none, 0, False)
        _answer(plan, plan.clock.t0, Float64(_nd_nan()), _state[W]("y", a[unsafe_offset=0], plan.n), 0, Int(counts[IN_NFEV]),
                Int(counts[IN_NJEV]), Int(counts[IN_NLU]), words, words, counts, counts, notices, result)
    _ = held^  # read through its addresses above


def ode_solver_step(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, table: NativeDescriptorCall, result: Int) raises:
    """scipy's `OdeSolver.step`."""
    if q[unsafe_offset=_I_STATUS] != 0:
        raise Error("RuntimeError: Attempt to step on a failed or finished solver.")
    if _wide(q):
        var given = _Given[DType.uint64](a, q, _I_Y_DTYPE, _I_ARGS_DTYPE, _I_WORDS_DTYPE)
        _step_in[DType.uint64](given.at(), q, f, table, result)
        _ = given^  # read through its addresses
    else:
        var given = _Given[DType.float32](a, q, _I_Y_DTYPE, _I_ARGS_DTYPE, _I_WORDS_DTYPE)
        _step_in[DType.float32](given.at(), q, f, table, result)
        _ = given^


def _step_in[W: DType](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, table: NativeDescriptorCall, result: Int) raises:
    """`ode_solver_step` of a call in the word W (`_Given`)."""
    var notices = List[String]()
    var lent = _solver_lent(q, _I_Y_DTYPE, _I_ARGS_DTYPE, _I_WORDS_DTYPE)
    var plan = _solver_plan[W](a, q, f, notices, lent)
    notices.clear()  # (the constructor said them)
    var before = List[Scalar[W]]()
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
    var none = List[Scalar[W]](length=1, fill=Scalar[W](0))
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
        var t_old = Float64(_nd_nan()) if ueq(before[_FS_T], Scalar[W](0)) else plan.clock.at(before[_FS_T_OLD])
        _answer(plan, plan.clock.at(before[_FS_T]), t_old, _state[W]("y", a[unsafe_offset=0], plan.n), status, nfev, njev, nlu, before, now,
                before_counts, counts, notices, result)
        return
    _answer(plan, plan.clock.at(record[0]), plan.clock.at(before[_FS_T]),
            _state[W]("y", Int(record.unsafe_ptr()) + stepper_bytes[W](), plan.n), status, nfev, njev, nlu, before, now, before_counts,
            counts, notices, result)
    _ = len(record)  # (read through its address)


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
    if _wide(q):
        var given = _Given[DType.uint64](a, q, _I_AT_Y_DTYPE, _I_AT_ARGS_DTYPE, _I_AT_WORDS_DTYPE)
        _evaluate_in[DType.uint64](given.at(), q, f, table, result)
        _ = given^  # read through its addresses
    else:
        var given = _Given[DType.float32](a, q, _I_AT_Y_DTYPE, _I_AT_ARGS_DTYPE, _I_AT_WORDS_DTYPE)
        _evaluate_in[DType.float32](given.at(), q, f, table, result)
        _ = given^


def _evaluate_in[W: DType](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, table: NativeDescriptorCall, result: Int) raises:
    """`ode_dense_evaluate` of a call in the word W (`_Given`)."""
    var notices = List[String]()
    var lent = _solver_lent(q, _I_AT_Y_DTYPE, _I_AT_ARGS_DTYPE, _I_AT_WORDS_DTYPE)
    var plan = _solver_plan[W](a, q, f, notices, lent)
    var shape = opt_shape(q, _A_AT)
    if a[unsafe_offset=_A_AT] == 0 or len(shape) > 1:
        raise Error("ValueError: `t` must be a float or a 1-D array.")
    var words = List[Scalar[W]]()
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
        fields.append(f5_field("y", stepper_dtype[W](), out_shape, False))
        f5_mint(fields^, result)
        return
    # the times since t0, rising: the body answers them in that order
    var order = List[Int](capacity=m)
    var times = List[Scalar[W]](capacity=m)
    for k in range(m):  # admission: the times
        var along = src[unsafe_offset=k] - plan.clock.t0 if plan.clock.tf >= plan.clock.t0 else plan.clock.t0 - src[unsafe_offset=k]
        var from_start = src[unsafe_offset=k] - start if plan.clock.tf >= plan.clock.t0 else start - src[unsafe_offset=k]
        if not (from_start >= 0.0) or not (along <= onumber(plan.clock.span)):
            raise _outside(src[unsafe_offset=k])
        times.append(oword[W](along))
        var lo = 0
        var hi = k
        while lo < hi:  # small-loop(log2 m steps)
            var middle = (lo + hi) // 2
            if ule(times[order[middle]], times[k]):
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
    var states = List[Scalar[W]](length=m * n, fill=Scalar[W](0))
    var record = _launch(table, plan, a[unsafe_offset=0], words, counts, states, 1, True)
    if Int(counts[IN_STEPS]) < 1 or not ule(times[order[m - 1]], record[0]):
        raise _outside(src[unsafe_offset=order[m - 1]])
    var y = List[Scalar[W]](length=m * n, fill=Scalar[W](0))
    for k in range(m):  # PACK: the states in the caller's order, a row a component
        for i in range(n):
            y[i * m + order[k]] = states[k * n + i]
    fields.append(_words_field("y", y, out_shape))
    f5_mint(fields^, result)
