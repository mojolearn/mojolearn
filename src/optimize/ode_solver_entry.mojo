# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""scipy.integrate's solver classes, a step a call (lane w804, 2026-12-23): RK23, RK45, DOP853, Radau, BDF, LSODA and their
DenseOutput, as four functions of the optimize family's entry (operations 19 to 22). The steps are solve_ivp's own: the
family table's operation 6 (optimize/ivp_body.mojo) takes up a workspace where the last call left it, so a solver IS that
workspace, and a step is one call of at most one step (IV_STEPS 1). No second body of any method.

THE STATE a solver object holds: `words` (2, W) and `counts` (2, K, int64 to a caller, as every integer an object holds),
the float32 workspace and the int32 words of
`ivp_problem`, row 0 before the last step and row 1 now. The dense output of a step is the same step taken once more from
row 0 with the times asked for as t_eval: one step's work a call, and the numbers solve_ivp gives at those times. What no
step has written is 0, and a step that ends the integration leaves row 1 as it was: every word is the same on every column.

THE REQUEST is solve_ivp's (optimize/ivp_fn_entry.mojo: fun, args, jac, the tolerances, max_step, first_step, the method),
read by its own `ivp_plan`, with these words in place of what a solver has not:
  arrays 1  t0; 2 t_bound (one number each); 4 words; 5 counts; 6 the times asked for; 7 t_old
  ints  73  the status (0 running, 1 finished, -1 failed); 84, 85, 17 nfev, njev, nlu so far
Python-free, no state. A step copies two workspaces: 4 (W + K) words beside the step's own work."""
from checks.numerics import _nd_nan
from core.fn_entry_kit import field_f64, field_i64
from core.fn_f5_shared import F5IntPtr, F5FloatPtr, f5_addr, f5_count, f5_field, f5_mint
from core.member_abi import MEMBER_F32, MEMBER_I64
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_USER
from core.native_descriptor_abi import NativeDescriptorCall
from core.native_descriptor_call import native_descriptor_call
from core.result_array import ResultArray, result_notices_append
from optimize.fn_shared import opt_put, opt_shape
from optimize.ivp_body import _FS_T, _FS_T_OLD
from optimize.ivp_fn_entry import IvpPlan, _band, ivp_plan
from optimize.lsoda_table import LsodaOptions
from optimize.words import (
    IN_NFEV, IN_NJEV, IN_NLU, IN_STATE, IN_STEPS, IV_COUNT, IV_FLOATS, IV_METHOD, IV_NT, IV_RECORD, IV_RESUME, IV_STEPS,
    IV_TIMES, IVP_FAILED, IVP_FINISHED, IVP_METHOD_LSODA, OPT_OP_IVP,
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
comptime _I_STATUS = 73
comptime _I_METHOD = 79
comptime _I_NFEV = 84
comptime _I_NJEV = 85
comptime _I_NLU = 17
comptime _F_MIN_STEP = 6
comptime _ADDRESSES = 16
comptime _INTS = 86

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]


def _one(a: F5IntPtr, q: F5IntPtr, k: Int, name: String) raises -> Float64:
    """Array k's one number."""
    if a[k] == 0 or f5_count(opt_shape(q, k)) != 1:
        raise Error("TypeError: " + String(_WHERE) + ": " + name + " must be one real number")
    return _F64P(unsafe_from_address=a[k])[0]


def _time(name: String, value: Float64) -> ResultArray:
    return field_f64(name, value)


def _solver_plan(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, mut notices: List[String]) raises -> IvpPlan:
    """solve_ivp's reading of the same call over (t0, t_bound), without events or t_eval."""
    if len(opt_shape(q, 0)) != 1:
        raise Error("ValueError: `y0` must be 1-dimensional.")
    var span: List[Float64] = [_one(a, q, 1, "t0"), _one(a, q, 2, "t_bound")]
    var addresses = List[Int](length=_ADDRESSES, fill=0)
    addresses[0] = a[0]
    addresses[1] = Int(span.unsafe_ptr())
    addresses[3] = a[3]
    for k in range(8, 11):  # small-loop(the tolerances and the Jacobian's matrix)
        addresses[k] = a[k]
    var ints = List[Int](capacity=_INTS)
    for k in range(_INTS):  # small-loop(the request's ints)
        ints.append(q[k])
    ints[1] = 1  # t_span's shape, (2,)
    ints[16] = 2
    ints[2] = 0
    ints[_I_STATUS] = 0  # solve_ivp's events
    var own = LsodaOptions()
    var given = String("")
    if q[_I_METHOD] == IVP_METHOD_LSODA:  # (the other classes have no such words)
        _band(f, own, "lband", "uband", String(_WHERE), given)
        if not (f[_F_MIN_STEP] >= 0.0):
            raise Error("ValueError: `min_step` must be nonnegative.")
        own.min_step = f[_F_MIN_STEP]
    var own_a: F5IntPtr = addresses.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    var own_q: F5IntPtr = ints.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    var plan = ivp_plan(own_a, own_q, f, String(_WHERE), "fun", False, own, String(""), notices)
    _ = len(span) + len(addresses) + len(ints)  # read through the addresses above
    return plan^


def _launch(table: NativeDescriptorCall, mut plan: IvpPlan, y: Int, mut words: List[Float32], mut counts: List[Int32],
            mut at_times: List[Float32], steps: Int, resume: Bool) raises -> List[Float32]:
    """At most `steps` steps from the workspace; answers the record, [t, y] a step."""
    plan.p[IV_STEPS] = steps
    plan.p[IV_RECORD] = 1  # a full record is what ends the call after its step
    plan.p[IV_RESUME] = 1 if resume else 0
    plan.p[IV_COUNT] = 1
    var record = List[Float32](length=max(steps * (1 + plan.n), 1), fill=Float32(0))
    _ = native_descriptor_call(table, OPT_OP_IVP,
        [y, Int(plan.c.unsafe_ptr()), Int(at_times.unsafe_ptr()), Int(record.unsafe_ptr()), Int(words.unsafe_ptr()),
         Int(counts.unsafe_ptr())], plan.p, List[Float64]())
    _ = len(plan.c) + len(at_times) + len(words) + len(counts)
    return record^


def _held(a: F5IntPtr, q: F5IntPtr, plan: IvpPlan, second: Bool, mut words: List[Float32], mut counts: List[Int32]) raises:
    """One row of the state the call gives: before the last step, or (second) now."""
    var words_shape = opt_shape(q, _A_WORDS)
    var counts_shape = opt_shape(q, _A_COUNTS)
    if (a[_A_WORDS] == 0 or a[_A_COUNTS] == 0 or f5_count(words_shape) != 2 * plan.words
            or f5_count(counts_shape) != 2 * plan.ints):
        raise Error("ValueError: " + String(_WHERE) + ": words and counts are not the state of a solver of this fun and method")
    var row = 1 if second else 0
    words.extend(Span(unsafe_ptr=_F32P(unsafe_from_address=a[_A_WORDS]) + row * plan.words, length=plan.words))
    var held = F5IntPtr(unsafe_from_address=a[_A_COUNTS]) + row * plan.ints
    for k in range(plan.ints):  # small-loop(a dozen ints and an implicit method's pivots)
        if held[k] < Int(Int32.MIN) or held[k] > Int(Int32.MAX):
            raise Error("ValueError: " + String(_WHERE) + ": counts are not the state of a solver of this fun and method")
        counts.append(Int32(held[k]))


def _answer(plan: IvpPlan, t: Float64, t_old: Float64, var y: ResultArray, status: Int, nfev: Int, njev: Int, nlu: Int,
            before: List[Float32], now: List[Float32], before_counts: List[Int32], now_counts: List[Int32],
            notices: List[String], result: Int) raises:
    """The fields a solver object holds."""
    var fields = List[ResultArray]()
    fields.append(_time("t", t))
    fields.append(y^)
    fields.append(_time("t_old", t_old))
    fields.append(field_i64("status", status))
    fields.append(field_i64("nfev", nfev))
    fields.append(field_i64("njev", njev))
    fields.append(field_i64("nlu", nlu))
    var both = List[Float32](capacity=2 * plan.words)
    both.extend(Span(before))
    both.extend(Span(now))
    fields.append(opt_put("words", both, 0, [2, plan.words]))
    var counts = f5_field("counts", MEMBER_I64, [2, plan.ints], False)
    var at = F5IntPtr(unsafe_from_address=f5_addr(counts))
    for k in range(plan.ints):  # small-loop(a dozen ints and an implicit method's pivots)
        at[k] = Int(before_counts[k])
        at[plan.ints + k] = Int(now_counts[k])
    fields.append(counts^)
    fields.append(field_i64("method", plan.p[IV_METHOD]))
    if len(notices) > 0:
        result_notices_append(fields, notices, List[Int](length=len(notices), fill=MEMBER_NOTICE_CATEGORY_USER))
    f5_mint(fields^, result)


def _state(name: String, address: Int, n: Int) -> ResultArray:
    """n float32 numbers at `address` as a field."""
    var field = f5_field(name, MEMBER_F32, [n], False)
    var dst = _F32P(unsafe_from_address=f5_addr(field))
    for i in range(n):  # PACK: the state
        dst[i] = _F32P(unsafe_from_address=address)[i]
    return field^


def ode_solver_start(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, table: NativeDescriptorCall, result: Int) raises:
    """A solver at (t0, y0): f there and the first step's size, as the classes' constructors compute them."""
    var notices = List[String]()
    var plan = _solver_plan(a, q, f, notices)
    var words = List[Float32](length=plan.words, fill=Float32(0))
    var counts = List[Int32](length=plan.ints, fill=Int32(0))
    var none = List[Float32](length=1, fill=Float32(0))
    _ = _launch(table, plan, a[0], words, counts, none, 0, False)
    _answer(plan, plan.clock.t0, Float64(_nd_nan()), _state("y", a[0], plan.n), 0, Int(counts[IN_NFEV]), Int(counts[IN_NJEV]),
            Int(counts[IN_NLU]), words, words, counts, counts, notices, result)


def ode_solver_step(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, table: NativeDescriptorCall, result: Int) raises:
    """scipy's `OdeSolver.step`."""
    if q[_I_STATUS] != 0:
        raise Error("RuntimeError: Attempt to step on a failed or finished solver.")
    var notices = List[String]()
    var plan = _solver_plan(a, q, f, notices)
    notices.clear()  # (the constructor said them)
    var before = List[Float32]()
    var before_counts = List[Int32]()
    _held(a, q, plan, True, before, before_counts)
    before_counts[IN_NFEV] = Int32(q[_I_NFEV])
    before_counts[IN_NJEV] = Int32(q[_I_NJEV])
    before_counts[IN_NLU] = Int32(q[_I_NLU])
    var now = before.copy()
    var counts = before_counts.copy()
    var none = List[Float32](length=1, fill=Float32(0))
    var record = _launch(table, plan, a[0], now, counts, none, 1, True)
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
        _answer(plan, plan.clock.at(before[_FS_T]), t_old, _state("y", a[0], plan.n), status, nfev, njev, nlu, before, now,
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
    f5_mint(fields^, result)


def ode_dense_evaluate(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, table: NativeDescriptorCall, result: Int) raises:
    """scipy's `DenseOutput.__call__` at times inside the last step: (n,) for one time, (n, m) for m."""
    var notices = List[String]()
    var plan = _solver_plan(a, q, f, notices)
    var shape = opt_shape(q, _A_AT)
    if a[_A_AT] == 0 or len(shape) > 1:
        raise Error("ValueError: `t` must be a float or a 1-D array.")
    var words = List[Float32]()
    var counts = List[Int32]()
    _held(a, q, plan, False, words, counts)
    var m = f5_count(shape)
    var n = plan.n
    var src = _F64P(unsafe_from_address=a[_A_AT])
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
        var along = src[k] - plan.clock.t0 if plan.clock.tf >= plan.clock.t0 else plan.clock.t0 - src[k]
        var from_start = src[k] - start if plan.clock.tf >= plan.clock.t0 else start - src[k]
        if not (from_start >= 0.0) or not (along <= Float64(plan.clock.span)):
            raise Error("ValueError: " + String(_WHERE) + ": a DenseOutput answers between t_old and t, got " + String(src[k]))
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
    plan.p[IV_FLOATS] = len(plan.c)
    plan.p[IV_NT] = m
    var states = List[Float32](length=m * n, fill=Float32(0))
    var record = _launch(table, plan, a[0], words, counts, states, 1, True)
    if Int(counts[IN_STEPS]) < 1 or not (times[order[m - 1]] <= record[0]):
        raise Error("ValueError: " + String(_WHERE) + ": a DenseOutput answers between t_old and t, got "
                    + String(src[order[m - 1]]))
    var y = List[Float32](length=m * n, fill=Float32(0))
    for k in range(m):  # PACK: the states in the caller's order, a row a component
        for i in range(n):
            y[i * m + order[k]] = states[k * n + i]
    fields.append(opt_put("y", y, 0, out_shape))
    f5_mint(fields^, result)
