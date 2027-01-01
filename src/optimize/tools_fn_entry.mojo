# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""scipy.optimize's line_search, approx_fprime, check_grad, rosen and its derivatives, lsq_linear, quadratic_assignment,
Bounds and LinearConstraint behind the C interface (lane w750, 2026-12-23; scipy 1.18.1: _linesearch.py, _optimize.py,
_lsq/lsq_linear.py, _qap.py, _constraints.py), on the call's own column (optimize/search_run.mojo) over
optimize/tools_body.mojo, trf_linear_body.mojo and qap_body.mojo.

quadratic_assignment's 'faq' takes each step's linear assignment from linear_sum_assignment's body
(optimize/lsa_body.mojo), on the same column.

Bounds and LinearConstraint are VALUES: the arrays minimize takes as `bounds` and `constraints`.

THE REQUEST (optimize/search_request.mojo): each function states its words."""
from std.math import ceildiv
from checks.numerics import _nd_add, _nd_inf, _nd_mul, _nd_nan, _nd_sub
from core.device_lent import LENT_INFINITE, LENT_NAN, device_view, lent_marks, lent_words  # lane w922
from core.fn_f5_shared import f5_addr, f5_count, f5_field, f5_ints, f5_lent, f5_mint, f5_singles, f5_text_field
from core.host_finite_scan import host_all_finite_f32
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work
from core.member_dtypes import MEMBER_F32, MEMBER_I32
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.step_run import StepRun
from core.sparse_admit import SPARSE_LAYOUT_BIT, sparse_admit_csr32, sparse_desc_read
from core.sparse_result import sparse_csr_fields
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_RUNTIME
from core.result_store import ResultArray
from optimize.device import OPT_TPB, _gid, _grid, _opt_ctx, _up_i32
from optimize.fn_shared import opt_one_value, opt_put, opt_put_flag, opt_put_int, opt_put_one, opt_ran_on_cpu
from optimize.asked_run import AskedObjective, asked_objective_of  # lane w1264: a program that calls the library
from optimize.asked_search import AskedProgram, AskedSolve
from optimize.many_asked import ManyAsked, many_lay, many_plan, many_round
from optimize.lent_parts import LentParts, S_DTYPE
from optimize.linalg_body import PF, PI, opt_abs, opt_sqrt
from optimize.lsa_body import LsaBody, lsa_in_room, lsa_min, lsa_room
from optimize.row_answers import RowAnswers
from optimize.qap_body import (
    AI_COUNT_HI, AI_COUNT_LO, AI_LEN, AI_SETTLED, AQ_FREE, AQ_LEN, AQ_MAXIMIZE, AQ_N, AQ_SEEDS, AQ_SEED_HI,
    AQ_SEED_LO, QAP_SINKHORN_POLL, QAP_SINKHORN_ROUNDS, QAP_STREAM, qap_gradient, qap_p, qap_rows, qap_state,
)
from optimize.search_cells import (
    SU_BOUNDED, SU_DIFFERENCE, SU_DIFFERENCE_BASE, SU_FQ_GRADIENT, SU_FQ_MOVE, SU_FQ_RANDOM, SU_FQ_RANDOM_MEAN,
    SU_FQ_RANDOM_ROWS, SU_FQ_SCORE, SU_FQ_SINK_COLS, SU_FQ_SINK_ROWS, SU_FQ_SINK_SETTLE, SU_FQ_SPREAD, SU_FQ_STEP, SU_FQ_STEP_ROW, SU_FQ_STEP_SPREAD, SU_LINE, SU_ROSEN, SU_SLOPE, SU_TRF, SU_TRF_LSMR,
    SU_TWO_OPT,
)
from optimize.search_cells import (  # lane w1264
    SU_ASKED_LINE, SU_DIFFERENCE_ASK, SU_DIFFERENCE_BASE_ASK, SU_DIFFERENCE_BASE_TAKE, SU_DIFFERENCE_TAKE, SU_SLOPE_TAKE,
)
from optimize.search_request import (
    S_FUN, S_FUN2, S_METHOD, S_OWN, SEARCH_MOST, SearchCall, SearchNotes, SearchOptions, block_put, plan_slots,
    plan_values,
)
from optimize.search_run import SearchRun
from optimize.tools_body import (
    EQ_ALONG, EQ_COUNT, EQ_LEN, EQ_N, EQ_PLAN, EQ_SLOTS, LF_AMAX, LF_C1, LF_C2, LF_LEN, LF_OLDER, LF_VALUE, LI_CALLS,
    LI_LEN, LI_NEW, LI_OK, LI_OLD, LI_STEP, LQ_BRACKETS, LQ_LEN, LQ_N, LQ_OLDER, LQ_PLAN, LQ_SLOPE, LQ_SLOTS,
    LQ_VALUE, LQ_X, ROSEN_HESSIAN, ROSEN_PRODUCT, ROSEN_VALUE, SI_COST, SI_LEN, SI_NIT, SI_OPTIMALITY, SI_STATUS,
    SQ_LEN, SQ_M, SQ_MAXITER, SQ_N, VQ_KIND, VQ_LEN, VQ_N, VQ_POINTS, bounded_scratch, difference_scratch,
    line_scratch,
)
from optimize.trf_linear_body import (
    ZI_LEN, ZQ_LEN, ZQ_LSMR_AUTO, ZQ_LSMR_MAXITER, ZQ_M, ZQ_MAXITER, ZQ_N, trf_linear_scratch,
)
from optimize.words import ROW_EQUAL, ROW_EQUAL_ASKED, ROW_LEAST, ROW_LEAST_HELD
from randstreams.stream import rs_normal_at, rs_permutation_at, rs_stream

#: scipy's text (_constraints.py LinearConstraint._input_validation)
comptime _UNEVEN = "ValueError: `lb`, `ub`, and `keep_feasible` must be broadcastable to shape `A.shape[0:1]`"

#: the forward difference's step when none is given: 2^-11.5, the square root of float32's epsilon (scipy's 1.49e-8 is
#: float64's: a float32 does not change by it)
comptime DIFFERENCE_STEP = Float32(3.4526698300124393e-04)
comptime CHECK_STREAM = UInt64(0xD5000000) << UInt64(32)


def _vector(n: Int) -> List[Int]:
    return List[Int](length=1, fill=n)


def _point(call: SearchCall, k: Int, name: String) raises -> Int:
    """The variables of array k, one point."""
    if not call.given(k):
        raise Error("TypeError: " + call.where + ": " + name + " is required")
    var shape = call.shape(k)
    if len(shape) > 1:
        raise call.refuse(name + " must have at most 1 dimension")
    var n = f5_count(shape)
    if n < 1:
        raise call.refuse(name + " is empty")
    return n


# ---------------------------------------------------------------- line_search


def line_search_run[DEVICE: Bool](call: SearchCall) raises:
    """Arrays 0 xk, 1 pk, 2 gfk; ints 84 old_fval given, 85 old_old_fval given, 86 maxiter; floats 0 c1, 1 c2, 2 amax
    (0: None), 3 old_fval, 4 old_old_fval."""
    var n = _point(call, 0, "xk")
    if _point(call, 1, "pk") != n:
        raise call.refuse("pk must have the length of xk")
    var c1 = call.f[unsafe_offset=0]
    var c2 = call.f[unsafe_offset=1]
    if not (0.0 < c1 and c1 < c2 and c2 < 1.0):
        raise Error("ValueError: 'c1' and 'c2' do not satisfy '0 < c1 < c2 < 1'.")
    if not (call.f[unsafe_offset=2] >= 0.0):
        raise call.refuse("amax must be positive, got " + String(call.f[unsafe_offset=2]))
    var maxiter = call.q[unsafe_offset=S_OWN + 2]
    if maxiter < 1 or maxiter > 100:
        raise call.refuse("maxiter must be in [1, 100], got " + String(maxiter))
    var asked = AskedObjective()  # lane w1264: `on`: f's program calls the library, and has no plan
    if call.q[unsafe_offset=S_FUN] != 0:
        asked = asked_objective_of(call.q[unsafe_offset=S_FUN])
    var plan = List[Float32]()
    var slots = 0
    var bound = LentParts()  # (args that lie on the device: the program's own, or their places in the plan)
    if asked.on:
        var there = LentParts()
        var args = call.args_behind(there)
        opt_one_value(asked.begin(n, args^, there, True, call.where), call.where, "f")
    else:
        plan = call.objective_laid(S_FUN, "f", n, bound)
        slots = plan_slots(plan)
    var a = List[Float32](length=LF_LEN, fill=Float32(0))
    a[LF_C1] = Float32(c1)
    a[LF_C2] = Float32(c2)
    a[LF_AMAX] = Float32(call.f[unsafe_offset=2])
    a[LF_VALUE] = Float32(call.f[unsafe_offset=3])
    a[LF_OLDER] = Float32(call.f[unsafe_offset=4])
    var q = List[Int32](length=LQ_LEN, fill=Int32(0))
    var parts = LentParts()  # (lane w922: the arrays that lie on the device)
    q[LQ_X] = Int32(call.put(0, a, parts))
    _ = call.put(1, a, parts)
    if call.given(2):
        if _point(call, 2, "gfk") != n:
            raise call.refuse("gfk must have the length of xk")
        _ = call.put(2, a, parts)
        q[LQ_SLOPE] = Int32(1)
    q[LQ_PLAN] = Int32(block_put(a, plan))
    bound.onto(Int(q[LQ_PLAN]), parts)
    q[LQ_N] = Int32(n)
    q[LQ_SLOTS] = Int32(slots)
    q[LQ_VALUE] = Int32(call.q[unsafe_offset=S_OWN])
    q[LQ_OLDER] = Int32(call.q[unsafe_offset=S_OWN + 1])
    q[LQ_BRACKETS] = Int32(maxiter)
    var kept = RowAnswers(parts.any() or asked.bound.any())
    var words: List[Float32]
    if asked.on:  # lane w1264: the trials in rounds (optimize/asked_search.mojo), each a value and a gradient of the program
        var solve = AskedSolve[DEVICE](a^, q, AskedProgram(asked^, n, True), AskedProgram(), AskedProgram(), n, 1, LI_LEN + n, 0,
                                       line_scratch(n, 0) + 1, 40 * n, parts, call.where)
        solve.solve[SU_ASKED_LINE]()
        words = solve.run.words(0, LI_LEN if kept.there else LI_LEN + n)
        if kept.there:
            kept.hold(solve.run)
    else:
        var r = SearchRun[DEVICE](a^, q^, LI_LEN + n, line_scratch(n, slots), 1, 40 * len(plan))
        r.lend(parts)
        r.run[SU_LINE](1)
        words = r.words(0, LI_LEN if kept.there else LI_LEN + n)
        if kept.there:
            kept.hold(r)
    var notes = SearchNotes()
    var ok = words[LI_OK] != Float32(0)
    if not ok:
        notes.add("The line search algorithm did not converge", MEMBER_NOTICE_CATEGORY_RUNTIME)
    var fields = List[ResultArray]()
    fields.append(opt_put_one("alpha", words[LI_STEP] if ok else _nd_nan()))
    fields.append(opt_put_int("fc", Int(words[LI_CALLS])))
    fields.append(opt_put_int("gc", Int(words[LI_CALLS])))
    fields.append(opt_put_one("new_fval", words[LI_NEW] if ok else _nd_nan()))
    fields.append(opt_put_one("old_fval", words[LI_OLD]))
    if ok and kept.there:
        kept.row(fields, "new_slope", LI_LEN, n, n, 1, _vector(n))
        kept.give(fields)
    else:
        fields.append(opt_put("new_slope", words, LI_LEN, _vector(n)) if ok else opt_put(
            "new_slope", List[Float32](length=n, fill=_nd_nan()), 0, _vector(n)))
    notes.mint(fields^, call.result)


# ---------------------------------------------------------------- approx_fprime, check_grad


def _steps(call: SearchCall, k: Int, n: Int) raises -> List[Float32]:
    """epsilon, array k: one step, one a variable, or DIFFERENCE_STEP."""
    if not call.given(k):
        return List[Float32](length=n, fill=DIFFERENCE_STEP)
    var e = call.array(k)
    if len(e) != 1 and len(e) != n:
        raise call.refuse("epsilon must hold one step, or one a variable")
    var l = List[Float32](capacity=n)
    for j in range(n):  # admission: the steps
        l.append(e[j if len(e) == n else 0])
        if l[j] == Float32(0) or not (opt_abs(l[j]) < _nd_inf()):
            raise call.refuse("epsilon must hold finite steps that are not 0")
    return l^


def _differences[DEVICE: Bool](call: SearchCall, n: Int, steps: List[Float32], along: List[Float32], plan: List[Float32],
                               bound: LentParts, mut asks: ManyAsked[DEVICE]) raises -> SearchRun[DEVICE]:
    """The run of the forward-difference Jacobian at array 0's n variables, its launches queued: the value's
    plan_values(plan) words, then the differences by rows as scipy's, or the one difference along `along` (when not
    empty). `bound`: the plan's args that lie on the device. `asks` (lane w1264): the program where it calls the library, `ManyAsked(plan)`: replayed at x0 and at each stepped
    point; the caller names it again after it has read the run's words."""
    var a = List[Float32]()
    var parts = LentParts()
    _ = call.put(0, a, parts)
    _ = block_put(a, steps)
    var q = List[Int32](length=EQ_LEN, fill=Int32(0))
    var units = n
    if len(along) > 0:
        q[EQ_ALONG] = Int32(block_put(a, along))
        units = 1
    var count = plan_values(plan)
    q[EQ_N] = Int32(n)
    q[EQ_PLAN] = Int32(block_put(a, plan))
    bound.onto(Int(q[EQ_PLAN]), parts)
    q[EQ_SLOTS] = Int32(plan_slots(plan))
    q[EQ_COUNT] = Int32(count)
    var state = count + units * count
    var span = units
    if asks.on:
        var none = ManyAsked[DEVICE]()
        span = many_lay(asks, none, units, 0, state, q, call.where)
    var r = SearchRun[DEVICE](a^, q^, state, difference_scratch(n, plan_slots(plan), count), units, len(plan))
    r.lend(parts)
    if asks.on:
        many_round[SU_DIFFERENCE_BASE_ASK, SU_DIFFERENCE_BASE_TAKE](r, asks, 1, span)
        many_round[SU_DIFFERENCE_ASK, SU_DIFFERENCE_TAKE](r, asks, units, span)
    else:
        r.run[SU_DIFFERENCE_BASE](1)
        r.run[SU_DIFFERENCE](units)
    return r^


def approx_fprime_run[DEVICE: Bool](call: SearchCall) raises:
    """Arrays 0 xk, 1 epsilon."""
    var n = _point(call, 0, "xk")
    var bound = LentParts()
    var plan = many_plan(call, S_FUN, "f", n, bound, False)  # (lane w1264: of a program that calls the library, its asking plan)
    var m = plan_values(plan)
    var asks = ManyAsked[DEVICE](plan, call.where)
    var r = _differences[DEVICE](call, n, _steps(call, 1, n), List[Float32](), plan, bound, asks)
    var fields = List[ResultArray]()
    var shape = _vector(n)
    if m != 1:
        shape = [m, n]
    var kept = RowAnswers(call.lent(0) or bound.any())
    if kept.there:
        kept.hold(r)
        kept.row(fields, "jac", m, m * n, m * n, 1, shape)
        kept.give(fields)
    else:
        fields.append(opt_put("jac", r.words(m, n * m), 0, shape))
    _ = asks.on  # (the replays' words are read by the queued launches until the waits above)
    f5_mint(fields^, call.result)


def check_grad_run[DEVICE: Bool](call: SearchCall) raises:
    """Arrays 0 x0, 1 epsilon; ints 73 grad (0: func's own derivative), 84 direction (0 'all', 1 'random')."""
    var n = _point(call, 0, "x0")
    var bound = LentParts()  # (args that lie on the device, their places in func's plan and in grad's)
    var plan = many_plan(call, S_FUN, "func", n, bound)  # (lane w1264: of a program that calls the library, its asking plan)
    var slope = plan.copy()
    var slope_bound = bound.copy()
    if call.q[unsafe_offset=S_FUN2] != 0:
        slope_bound = LentParts()
        slope = many_plan(call, S_FUN2, "grad", n, slope_bound, False)
        if plan_values(slope) != n:
            raise call.refuse("the program of grad must answer " + String(n) + " values, one a variable; it answers "
                              + String(plan_values(slope)))
    var a = List[Float32]()
    var parts = LentParts()
    _ = call.put(0, a, parts)
    var q = List[Int32](length=EQ_LEN, fill=Int32(0))
    q[EQ_N] = Int32(n)
    q[EQ_PLAN] = Int32(block_put(a, slope))
    slope_bound.onto(Int(q[EQ_PLAN]), parts)
    q[EQ_SLOTS] = Int32(plan_slots(slope))
    # slope_unit reads 1 as "differentiate it": a program of the gradient says how many values it answers, 0 for one
    q[EQ_COUNT] = Int32(1 if call.q[unsafe_offset=S_FUN2] == 0 else (n if n > 1 else 0))
    var state = n
    var slope_asks = ManyAsked[DEVICE](slope, call.where)
    if slope_asks.on:
        var none = ManyAsked[DEVICE]()
        _ = many_lay(slope_asks, none, 1, 0, state, q, call.where)
    var r = SearchRun[DEVICE](a^, q^, state, 2 * plan_slots(slope), 1, 2 * len(slope))
    r.lend(parts)
    if slope_asks.on:  # (the function's own gradient is the program's backward)
        many_round[SU_DIFFERENCE_BASE_ASK, SU_SLOPE_TAKE](r, slope_asks, 1, 1, 0, call.q[unsafe_offset=S_FUN2] == 0)
    else:
        r.run[SU_SLOPE](1)
    var g = r.words(0, n)
    _ = slope_asks.on  # (the replay's words are read by the queued launches until the wait above)
    var steps = _steps(call, 1, n)
    var total = Float32(0)
    var asks = ManyAsked[DEVICE](plan, call.where)
    if call.q[unsafe_offset=S_OWN] == 0:
        var d = _differences[DEVICE](call, n, steps, List[Float32](), plan, bound, asks).words(1, n)
        for j in range(n):  # PACK: the norm of the difference, ascending
            var e = _nd_sub(g[j], d[j])
            total = _nd_add(total, _nd_mul(e, e))
        total = opt_sqrt(total)
    else:
        var stream = rs_stream(call.seed(), CHECK_STREAM)
        var v = List[Float32](capacity=n)
        var along = Float32(0)
        for j in range(n):  # PACK: the direction's words, and the gradient along it
            v.append(rs_normal_at(stream, UInt64(j), Float32(0), Float32(1)))
            along = _nd_add(along, _nd_mul(g[j], v[j]))
        total = opt_abs(_nd_sub(along, _differences[DEVICE](call, n, steps, v, plan, bound, asks).words(1, 1)[0]))
    _ = asks.on  # (the replays' words are read by the queued launches until the waits above)
    var fields = List[ResultArray]()
    fields.append(opt_put_one("err", total))
    f5_mint(fields^, call.result)


# ---------------------------------------------------------------- rosen and its derivatives


def rosen_run[DEVICE: Bool](call: SearchCall, kind: Int) raises:
    """Arrays 0 x, 1 p (rosen_hess_prod). rosen and rosen_der take x of any rank, its first axis the variables."""
    if not call.given(0):
        raise Error("TypeError: " + call.where + ": x is required")
    var shape = call.shape(0)
    var total = f5_count(shape)
    if len(shape) < 1 or total < 1:
        raise call.refuse("x must hold at least one variable")
    var n = shape[0]
    if kind >= ROSEN_HESSIAN and len(shape) != 1:
        raise call.refuse("x must have 1 dimension")
    var points = total // n
    var a = List[Float32]()
    var parts = LentParts()  # (lane w922: x and p that lie on the device)
    _ = call.put(0, a, parts, kind != ROSEN_PRODUCT)
    if kind == ROSEN_PRODUCT:
        if _point(call, 1, "p") != n:
            raise call.refuse("p must have the length of x")
        _ = call.put(1, a, parts, True)
    var q = List[Int32](length=VQ_LEN, fill=Int32(0))
    q[VQ_N] = Int32(n)
    q[VQ_POINTS] = Int32(points)
    q[VQ_KIND] = Int32(kind)
    var out_shape = List[Int]()
    var units = points
    var words = total
    if kind == ROSEN_VALUE:
        words = points
        for k in range(1, len(shape)):  # small-loop(x's other axes)
            out_shape.append(shape[k])
    elif kind == ROSEN_HESSIAN:
        units = n
        words = n * n
        out_shape = [n, n]
    else:
        out_shape = shape.copy()
    var r = SearchRun[DEVICE](a^, q^, words, 2 * n, units, 20 * n, parts.room)
    r.lend(parts)
    r.run[SU_ROSEN](units)
    var fields = List[ResultArray]()
    var name = String("der")
    if kind == ROSEN_VALUE:
        name = String("f")
    elif kind == ROSEN_HESSIAN:
        name = String("hess")
    elif kind == ROSEN_PRODUCT:
        name = String("v")
    # (rosen of one point is one number: a host value, as every number a function answers)
    var kept = RowAnswers(parts.any() and len(out_shape) > 0)
    if kept.there:
        kept.hold(r)
        kept.row(fields, name^, 0, words, words, 1, out_shape)
        kept.give(fields)
    else:
        fields.append(opt_put(name, r.words(0, words), 0, out_shape))
    f5_mint(fields^, call.result)


# ---------------------------------------------------------------- lsq_linear


def _linear_message(status: Int) -> String:
    """scipy/optimize/_lsq/lsq_linear.py TERMINATION_MESSAGES."""
    if status == 0:
        return "The maximum number of iterations is exceeded."
    if status == 1:
        return "The first-order optimality measure is less than `tol`."
    if status == 2:
        return "The relative change of the cost function is less than `tol`."
    if status == 3:
        return "The unconstrained solution is optimal."
    return "The algorithm was not able to make progress on the last iteration."


def _linear_sides(call: SearchCall, k: Int, n: Int, none: Float32, mut dst: List[Float32]) raises:
    if not call.given(k):
        for _ in range(n):  # admission: the variables
            dst.append(none)
        return
    var shape = call.shape(k)
    var side = call.array(k)
    if len(shape) > 1 or (len(shape) == 1 and len(side) != n):
        raise Error("ValueError: Bounds have wrong shape.")
    for j in range(n):  # admission: the variables' bounds
        dst.append(side[j if len(shape) == 1 else 0])


def _by_columns(A: List[Float32], m: Int, n: Int, mut dst: List[Float32], at: Int):
    """The row-major m x n matrix by columns into dst[at ..] (admission: the run's copy of the caller's matrix), the
    columns across the host's workers."""
    var tasks = host_predict_task_count_work(n, m * n)
    var chunk = ceildiv(n, tasks)
    var dst_at = Int(dst.unsafe_ptr())

    def task(u: Int) {imm A, imm dst_at, imm m, imm n, imm at, imm chunk}:
        for k in range(u * chunk, min(n, (u + 1) * chunk)):  # admission: one host task's columns, its own words of dst
            var col = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=dst_at).unsafe_offset(at).unsafe_offset(k * m)
            for i in range(m):  # admission: one column
                col[unsafe_offset=i] = A[i * n + k]

    host_parallelize(task, tasks)
    _ = len(dst)


def _finite_array[DEVICE: Bool](call: SearchCall, k: Int, count: Int) raises -> Bool:
    """Whether array k's `count` words are finite: the host's scan, or one launch over words that lie on the device."""
    comptime if DEVICE:
        if call.lent(k):
            return (lent_marks(_opt_ctx(), call.a[unsafe_offset=k], count) & (LENT_NAN | LENT_INFINITE)) == 0
    return host_all_finite_f32(f5_singles(call.a[unsafe_offset=k]), count)


def by_columns_kernel(src: PF, dst: PF, m: Int64, n: Int64, words: Int64):
    """Thread t: word t of the row-major m x n matrix written by columns (`_by_columns`)."""
    var t = _gid()
    if t < Int(words):
        var k = t // Int(m)
        dst[unsafe_offset=t] = src[unsafe_offset=(t - k * Int(m)) * Int(n) + k]


def _linear_lend[DEVICE: Bool](mut r: SearchRun[DEVICE], call: SearchCall, first: Int, m: Int, n: Int,
                               limits: List[Float32], parts: LentParts) raises:
    """lsq_linear's arrays into the run's block on a GPU, whose word `first` A's columns start at: A by one launch, then
    b and the bounds behind it. A that lies on the device is read there; a host A goes up as the caller wrote it, one
    transfer, and the same launch writes it by columns (lane w996: the CPU ordered a host A by columns before its
    upload, `_by_columns`, which a CPU library still does for itself). Nothing for a CPU library but `parts`."""
    comptime if DEVICE:
        var words = m * n
        var source = lent_words[DType.float32](r.ctx[0], call.a[unsafe_offset=0], words, call.lent(0))
        r.ctx[0].enqueue_function[by_columns_kernel](source.unsafe_ptr(), r.a.at().unsafe_offset(first), Int64(m), Int64(n),
                                                     Int64(words), grid_dim=(_grid(words), 1, 1),
                                                     block_dim=(OPT_TPB, 1, 1))
        if call.lent(1):
            r.a.lend(first + words, call.a[unsafe_offset=1], m)
        else:
            r.a.put(first + words, call.array(1))
        r.a.put(first + words + m, limits)  # (waits: the launch above has read `source`)
        _ = source^  # a view of the caller's device words, or the upload of its host ones: held past that wait
    r.lend(parts)


def _linear_words[DEVICE: Bool](r: SearchRun[DEVICE], mut kept: RowAnswers, info: Int, count: Int) raises -> List[Float32]:
    """The answer's words; of a call that was lent an array its `count` info words alone, the vectors held in `kept`."""
    if kept.there:
        kept.hold(r)
        return r.words(info, count)
    return r.words(0, info + count)


def _linear_there(call: SearchCall, mut kept: RowAnswers, info: List[Float32], m: Int, n: Int) raises:
    """The RESULT of a call that was lent an array: the fields of `lsq_linear_run`, its vectors on the device."""
    var status = Int(info[SI_STATUS])
    var texts = List[String]()
    texts.append(_linear_message(status))
    var fields = List[ResultArray]()
    kept.row(fields, "x", 0, n, n, 1, _vector(n))
    kept.row(fields, "fun", 2 * n, m, m, 1, _vector(m))
    fields.append(opt_put_one("cost", info[SI_COST]))
    fields.append(opt_put_one("optimality", info[SI_OPTIMALITY]))
    kept.wholes(fields, "active_mask", 2 * n + m, n)
    kept.row(fields, "unbounded_sol", n, n, n, 1, _vector(n))
    fields.append(opt_put_int("nit", Int(info[SI_NIT])))
    fields.append(opt_put_int("status", status))
    fields.append(f5_text_field("message", texts, 0))
    fields.append(opt_put_flag("success", status > 0))
    kept.give(fields)
    f5_mint(fields^, call.result)


def lsq_linear_run[DEVICE: Bool](call: SearchCall) raises:
    """Arrays 0 A, 1 b, 2 lb, 3 ub; ints 77 the method (0 'trf', 1 'bvls'), 84 max_iter (-1: None), 85 lsq_solver
    (0 'exact', 1 'lsmr'), 86 lsmr_tol (0 None, 1 'auto', 2 a number), 87 lsmr_maxiter (-1: None); floats 0 tol,
    1 lsmr_tol."""
    if not call.given(0) or not call.given(1):
        raise Error("TypeError: " + call.where + ": A and b are required")
    var sa = call.shape(0)
    if len(sa) > 2:
        raise Error("ValueError: `A` must have at most 2 dimensions.")
    var n = sa[len(sa) - 1] if len(sa) > 0 else 1
    var m = sa[0] if len(sa) == 2 else 1
    var maxiter = call.q[unsafe_offset=S_OWN]
    if maxiter == 0 or maxiter < -1:
        raise Error("ValueError: `max_iter` must be None or positive integer.")
    if len(call.shape(1)) > 1:
        raise Error("ValueError: `b` must have at most 1 dimension.")
    if f5_count(call.shape(1)) != m:
        raise Error("ValueError: Inconsistent shapes between `A` and `b`.")
    if m < 1 or n < 1:
        raise call.refuse("A is empty")
    if not _finite_array[DEVICE](call, 0, m * n) or not _finite_array[DEVICE](call, 1, m):
        raise Error("ValueError: array must not contain infs or NaNs")
    var limits = List[Float32](capacity=2 * n)
    _linear_sides(call, 2, n, -_nd_inf(), limits)
    _linear_sides(call, 3, n, _nd_inf(), limits)
    for j in range(n):  # admission: the bounds, in order
        if not (limits[j] < limits[n + j]):
            raise Error("ValueError: Each lower bound must be strictly less than each upper bound.")
    var tol = call.f[unsafe_offset=0]
    if not (tol >= 0.0):
        raise call.refuse("tol must be nonnegative, got " + String(tol))
    var trf = call.q[unsafe_offset=S_METHOD] == 0
    var lsmr = call.q[unsafe_offset=S_OWN + 1] == 1
    if lsmr and not trf:
        raise Error("ValueError: method='bvls' can't be used with lsq_solver='lsmr'")
    var lsmr_kind = call.q[unsafe_offset=S_OWN + 2]
    var lsmr_maxiter = call.q[unsafe_offset=S_OWN + 3]
    if lsmr_kind == 2 and not (call.f[unsafe_offset=1] > 0.0):
        raise Error("ValueError: `lsmr_tol` must be None, 'auto', or positive float.")
    if lsmr_maxiter == 0 or lsmr_maxiter < -1:
        raise Error("ValueError: `lsmr_maxiter` must be None or positive integer.")
    if maxiter > SEARCH_MOST or lsmr_maxiter > SEARCH_MOST:
        raise call.refuse("max_iter and lsmr_maxiter must be at most 16777216")
    var a = List[Float32](length=1, fill=Float32(tol))
    if trf:
        a.append(Float32(call.f[unsafe_offset=1] if lsmr_kind == 2 else 0.01 * tol))
    # lane w922: an A on the device is written by columns there (`_linear_lend`), and what follows it goes up behind it; a b
    # there is copied there. Lane w996: in a GPU library a host A too (the block's words for it are the device's alone)
    var first = len(a)
    var parts = LentParts()
    var room = 0
    if DEVICE or call.lent(0):
        room = m * n + m + 2 * n
    else:
        a.resize(first + m * n, Float32(0))
        _by_columns(call.array(0), m, n, a, first)
        _ = call.put(1, a, parts)
        _ = block_put(a, limits)
    var kept = RowAnswers(call.lent(0) or call.lent(1))
    var info = 3 * n + m
    var s = List[Float32]()
    if trf:
        var q = List[Int32](length=ZQ_LEN, fill=Int32(0))
        q[ZQ_M] = Int32(m)
        q[ZQ_N] = Int32(n)
        q[ZQ_MAXITER] = Int32(maxiter if maxiter > 0 else 100)
        q[ZQ_LSMR_MAXITER] = Int32(lsmr_maxiter if lsmr_maxiter > 0 else min(m, n))
        q[ZQ_LSMR_AUTO] = Int32(1 if lsmr_kind == 1 else 0)
        var r = SearchRun[DEVICE](a^, q^, info + ZI_LEN, trf_linear_scratch(m, n, lsmr), 1, 20 * m * n * n, room)
        _linear_lend(r, call, first, m, n, limits, parts)
        if lsmr:
            r.run[SU_TRF_LSMR](1)
        else:
            r.run[SU_TRF](1)
        s = _linear_words(r, kept, info, ZI_LEN)
    else:
        var q = List[Int32](length=SQ_LEN, fill=Int32(0))
        q[SQ_M] = Int32(m)
        q[SQ_N] = Int32(n)
        q[SQ_MAXITER] = Int32(maxiter)
        var r = SearchRun[DEVICE](a^, q^, info + SI_LEN, bounded_scratch(m, n), 1, m * n * n, room)
        _linear_lend(r, call, first, m, n, limits, parts)
        r.run[SU_BOUNDED](1)
        s = _linear_words(r, kept, info, SI_LEN)
    if kept.there:
        _linear_there(call, kept, s, m, n)
        return
    var x = List[Float32](capacity=n)
    var free = List[Float32](capacity=n)
    var active = f5_field("active_mask", MEMBER_I32, _vector(n), True)
    var held = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=f5_addr(active))
    for j in range(n):  # PACK: the variables
        x.append(s[j])
        free.append(s[n + j])
        held[unsafe_offset=j] = Int32(Int(s[2 * n + m + j]))
    var residual = List[Float32](capacity=m)
    for i in range(m):  # PACK: the rows
        residual.append(s[2 * n + i])
    # (the two units put the cost, the optimality, nit and the status at the same places)
    var cost = s[info + SI_COST]
    var optimality = s[info + SI_OPTIMALITY]
    var nit = Int(s[info + SI_NIT])
    var status = Int(s[info + SI_STATUS])
    var texts = List[String]()
    texts.append(_linear_message(status))
    var fields = List[ResultArray]()
    fields.append(opt_put("x", x, 0, _vector(n)))
    fields.append(opt_put("fun", residual, 0, _vector(m)))
    fields.append(opt_put_one("cost", cost))
    fields.append(opt_put_one("optimality", optimality))
    fields.append(active^)
    fields.append(opt_put("unbounded_sol", free, 0, _vector(n)))
    fields.append(opt_put_int("nit", nit))
    fields.append(opt_put_int("status", status))
    fields.append(f5_text_field("message", texts, 0))
    fields.append(opt_put_flag("success", status > 0))
    f5_mint(fields^, call.result)


# ---------------------------------------------------------------- quadratic_assignment


def _matches(call: SearchCall, k: Int, n: Int, name: String, many: String, mut left: List[Int],
             mut right: List[Int]) raises:
    """partial_match or partial_guess, rows (a node of A, a node of B), with scipy's checks."""
    if not call.given(k):
        return
    var shape = call.shape(k)
    var count = f5_count(shape)
    if count == 0:
        return
    var cols = shape[len(shape) - 1]
    var rows = count // max(cols, 1)
    if rows > n:
        raise Error("ValueError: `" + name + "` can have only " + many)
    if cols != 2:
        raise Error("ValueError: `" + name + "` must have two columns")
    if len(shape) > 2:
        raise Error("ValueError: `" + name + "` must have exactly two dimensions")
    var src = f5_ints(call.a[unsafe_offset=k])  # (int64, the schema's cast)
    var seen = List[Bool](length=2 * n, fill=False)
    for r in range(rows):  # admission: the pairs
        for side in range(2):  # small-loop(the two nodes)
            var v = Int(src[unsafe_offset=2 * r + side])
            if v < 0:
                raise Error("ValueError: `" + name + "` must contain only positive indices")
            if v >= n:
                raise Error("ValueError: `" + name + "` entries must be less than number of nodes")
            if seen[side * n + v]:
                raise Error("ValueError: `" + name + "` column entries must be unique")
            seen[side * n + v] = True
            if side == 0:
                left.append(v)
            else:
                right.append(v)


def _others(taken: List[Int], n: Int) -> List[Int]:
    """The nodes that are not in `taken`, ascending."""
    var marks = List[Bool](length=n, fill=False)
    for k in range(len(taken)):  # admission: the nodes taken
        marks[taken[k]] = True
    var l = List[Int]()
    for v in range(n):  # admission: the nodes
        if not marks[v]:
            l.append(v)
    return l^


def _shuffled(nodes: List[Int], seed: UInt64) -> List[Int]:
    """The nodes in the seed's order (randstreams' permutation)."""
    var l = List[Int](capacity=len(nodes))
    var stream = rs_stream(seed, UInt64(QAP_STREAM) << UInt64(32) | UInt64(1))
    for k in range(len(nodes)):  # admission: the nodes
        l.append(nodes[Int(rs_permutation_at(stream, UInt64(len(nodes)), UInt64(k)))])
    return l^


def _in_order(M: List[Float32], order: List[Int], n: Int, mut dst: List[Float32], at: Int):
    """The n x n matrix M with its rows and columns in `order`, into dst[at ..] (admission: the run's copy of the
    caller's matrix), the rows across the host's workers."""
    var tasks = host_predict_task_count_work(n, n * n)
    var chunk = ceildiv(n, tasks)
    var dst_at = Int(dst.unsafe_ptr())

    def task(u: Int) {imm M, imm order, imm dst_at, imm n, imm at, imm chunk}:
        for i in range(u * chunk, min(n, (u + 1) * chunk)):  # admission: one host task's rows, its own words of dst
            var row = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=dst_at).unsafe_offset(at).unsafe_offset(i * n)
            var src = order[i] * n
            for j in range(n):  # admission: one row
                row[unsafe_offset=j] = M[src + order[j]]

    host_parallelize(task, tasks)
    _ = len(dst)


def in_order_kernel(src: PF, order: PI, dst: PF, n_in: Int64, words: Int64):
    """Thread t: word t of the n x n matrix with its rows and columns in `order` (`_in_order`)."""
    var t = _gid()
    if t < Int(words):
        var n = Int(n_in)
        var i = t // n
        dst[unsafe_offset=t] = src[unsafe_offset=Int(order[unsafe_offset=i]) * n + Int(order[unsafe_offset=t - i * n])]


def _graph_there[DEVICE: Bool](mut r: SearchRun[DEVICE], call: SearchCall, k: Int, order: List[Int], n: Int) raises:
    """Graph k (0 A, 1 B) into its place in the run's block on a GPU, its nodes in `order` (none: as they are): one that
    lies on the device is read there, a host one goes up as the caller wrote it, and one launch writes either in order
    (lane w996: a host graph was put in order on the CPU first)."""
    comptime if DEVICE:
        var at = 1 + k * n * n
        if len(order) == 0:
            if call.lent(k):
                r.a.lend(at, call.a[unsafe_offset=k], n * n)
            else:
                r.a.put(at, call.array(k))
            return
        var nodes = List[Int32](capacity=n)
        for i in range(n):  # admission: the nodes
            nodes.append(Int32(order[i]))
        var held = _up_i32(r.ctx[0], nodes)
        var source = lent_words[DType.float32](r.ctx[0], call.a[unsafe_offset=k], n * n, call.lent(k))
        r.ctx[0].enqueue_function[in_order_kernel](source.unsafe_ptr(), held.unsafe_ptr(), r.a.at().unsafe_offset(at), Int64(n),
                                                   Int64(n * n), grid_dim=(_grid(n * n), 1, 1),
                                                   block_dim=(OPT_TPB, 1, 1))
        r.ctx[0].synchronize()
        _ = held^
        _ = source^
    else:
        raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")


def _assign[DEVICE: Bool](r: SearchRun[DEVICE], at: Int, u: Int, maximize: Bool, mut cost: List[Float64],
                          mut room: List[StepRun[LsaBody, not MEMBER_ROUTE_COLUMN_HOST]]) raises:
    """The linear assignment of the u x u matrix the run holds from s[at] on, its columns as numbers into s[AI_LEN ..]: on
    the device the matrix and the columns stay there (optimize/lsa_body.mojo `lsa_in_room`; lane w922: both crossed
    to the host at every step of the method), on the host through `cost`, the same body on the same numbers. `room`: the
    device's words of the assignments, made at the first step and kept for the others (they were made and freed a step);
    the columns' launch is queued, as the step's own that read them are."""
    comptime if DEVICE:
        if len(room) == 0:
            room.append(lsa_room(r.ctx[0], u, u))
        var matrix = Int(r.s.at().unsafe_offset(at))
        var columns = Int(r.s.at().unsafe_offset(AI_LEN))
        lsa_in_room[False, False](room[0], matrix, u, u, maximize, columns, columns)
    else:
        var rows = List[Int]()
        var cols = List[Int]()
        _widen(r.words(at, u * u), cost)
        lsa_min(r.ctx.copy(), Int(cost.unsafe_ptr()), u, u, maximize, rows, cols)
        _ = len(cost)
        r.write(AI_LEN, _float_words(cols))


def _score[DEVICE: Bool](r: SearchRun[DEVICE], n: Int, u: Int) raises -> Float32:
    """The objective of the assignment held: the rows' sums, in order."""
    r.run[SU_FQ_SCORE](n)
    var rows = r.words(qap_rows(n, u), n)
    var total = Float32(0)
    for i in range(n):  # PACK: the rows, ascending
        total = _nd_add(total, rows[i])
    return total


def assignment_run[DEVICE: Bool](call: SearchCall) raises:
    """Arrays 0 A, 1 B, 2 partial_match, 3 partial_guess, 4 P0; ints 77 the method (0 'faq', 1 '2opt'), 84 init (0
    'barycenter', 1 'randomized'); the options maximize, maxiter, tol, shuffle_input."""
    if not call.given(0) or not call.given(1):
        raise Error("TypeError: " + call.where + ": A and B are required")
    var sa = call.shape(0)
    var sb = call.shape(1)
    if len(sa) != 2 or len(sb) != 2:
        raise Error("ValueError: `A` and `B` must have exactly two dimensions")
    if sa[0] != sa[1]:
        raise Error("ValueError: `A` must be square")
    if sb[0] != sb[1]:
        raise Error("ValueError: `B` must be square")
    if sa[0] != sb[0]:
        raise Error("ValueError: `A` and `B` matrices must be of equal size")
    var n = sa[0]
    if n > 16384:
        raise call.refuse("at most 16384 nodes are taken")
    var faq = call.q[unsafe_offset=S_METHOD] == 0
    var left = List[Int]()
    var right = List[Int]()
    _matches(call, 2, n, "partial_match", "as many seeds as there are nodes", left, right)
    var notes = SearchNotes()
    var o = SearchOptions(call)
    var maximize = o.number("maximize", 0.0) != 0.0
    var maxiter = 30
    var tol = 0.03
    var shuffle = False
    if faq:
        maxiter = o.whole("maxiter", 30)
        tol = o.number("tol", 0.03)
        shuffle = o.number("shuffle_input", 0.0) != 0.0
        if maxiter <= 0:
            raise Error("ValueError: 'maxiter' must be a positive integer")
        if not (tol > 0.0):
            raise Error("ValueError: 'tol' must be a positive float")
        if call.given(3):
            raise call.refuse("partial_guess is an option of method='2opt'")
    elif call.given(4) or call.q[unsafe_offset=S_OWN] != 0:
        raise call.refuse("P0 and init are options of method='faq'")
    o.finish(notes)
    var there = call.lent(0) or call.lent(1)  # lane w922: a graph on the device is put in order there (`_graph_there`)
    var perm = List[Int](length=n, fill=0)
    var seeds = len(left)
    for k in range(seeds):  # admission: the matched nodes
        perm[left[k]] = right[k]
    var fun = Float32(0)
    var nit = 0
    var seed = call.seed()
    if faq and seeds < n and n > 0:
        # the matched nodes first, on both sides
        var order_a = left.copy()
        var order_b = right.copy()
        var rest_a = _others(left, n)
        var rest_b = _others(right, n)
        if shuffle:
            rest_b = _shuffled(rest_b, seed)
        for k in range(len(rest_a)):  # admission: the free nodes
            order_a.append(rest_a[k])
            order_b.append(rest_b[k])
        var u = n - seeds
        # lane w996: a GPU library puts the graphs in order on the device whether they lie there or come up as the caller
        # wrote them (`_graph_there`): the CPU ordered host graphs before their upload (`_in_order`, which a CPU library
        # still does for itself)
        var ordered_there = DEVICE or there
        var a = List[Float32](length=1 if ordered_there else 1 + 2 * n * n, fill=Float32(tol))
        if not ordered_there:
            _in_order(call.array(0), order_a, n, a, 1)
            _in_order(call.array(1), order_b, n, a, 1 + n * n)
        var r = SearchRun[DEVICE](a^, _qap_words(n, seeds, maximize, seed, List[Int]()), qap_state(n, u), 2 * u, n * n, n,
                                  2 * n * n if ordered_there else 0)
        if ordered_there:
            _graph_there(r, call, 0, order_a, n)
            _graph_there(r, call, 1, order_b, n)
        _start_matrix(r, call, n, u)
        var cost = List[Float64](length=0 if DEVICE else u * u, fill=0.0)  # (the host's: `_assign`)
        var room = List[StepRun[LsaBody, not MEMBER_ROUTE_COLUMN_HOST]]()  # (the device's: one, from the first step on)
        for _ in range(maxiter):  # driver-loop: over Frank and Wolfe's steps (each reads the last)
            nit += 1
            r.run[SU_FQ_SPREAD](n * n)
            r.run[SU_FQ_GRADIENT](u * u)
            _assign(r, qap_gradient(n, u), u, maximize, cost, room)
            r.run[SU_FQ_STEP_SPREAD](u * u)
            r.run[SU_FQ_STEP_ROW](u)
            r.run[SU_FQ_STEP](1)
            r.run[SU_FQ_MOVE](u * u)
            if r.words(AI_SETTLED, 1)[0] != Float32(0):
                break
        _assign(r, qap_p(n), u, True, cost, room)
        var cols = r.words(AI_LEN, u)
        _ = len(room)  # (read by the launches queued before that wait)
        var held = List[Float32](capacity=n)
        for k in range(n):  # PACK: the assignment in the new order
            held.append(Float32(k if k < seeds else seeds + Int(cols[k - seeds])))
            perm[order_a[k]] = order_b[Int(held[k])]
        r.write(AI_LEN, held)
        fun = _score(r, n, u)
    elif n > 0:
        var guess_a = List[Int]()
        var guess_b = List[Int]()
        if not faq:
            _matches(call, 3, n, "partial_guess", "as many entries as there are nodes", guess_a, guess_b)
        var free = _others(left, n)
        if not faq and seeds < n:
            _first_permutation(perm, left, right, guess_a, guess_b, n, seed)
        else:
            free = List[Int]()
        var a = List[Float32](length=1, fill=Float32(tol))
        if not there:
            _ = block_put(a, call.array(0))
            _ = block_put(a, call.array(1))
        var r = SearchRun[DEVICE](a^, _qap_words(n, 0, maximize, seed, free), qap_state(n, n), 1, n, n,
                                  2 * n * n if there else 0)
        if there:
            _graph_there(r, call, 0, List[Int](), n)
            _graph_there(r, call, 1, List[Int](), n)
        r.write(AI_LEN, _float_words(perm))
        if len(free) > 0:
            r.run[SU_TWO_OPT](1)
            var s = r.words(0, AI_LEN + n)
            nit = Int(s[AI_COUNT_LO]) + 1048576 * Int(s[AI_COUNT_HI])
            for k in range(n):  # PACK: the permutation
                perm[k] = Int(s[AI_LEN + k])
        fun = _score(r, n, n)
    var col = f5_field("col_ind", MEMBER_I32, _vector(n), True)
    var dst = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=f5_addr(col))
    for k in range(n):  # PACK: the permutation
        dst[unsafe_offset=k] = Int32(perm[k])
    var fields = List[ResultArray]()
    fields.append(col^)
    fields.append(opt_put_one("fun", fun))
    fields.append(opt_put_int("nit", nit))
    notes.mint(fields^, call.result)


def _qap_words(n: Int, seeds: Int, maximize: Bool, seed: UInt64, free: List[Int]) -> List[Int32]:
    var q = List[Int32](length=AQ_LEN + len(free), fill=Int32(0))
    q[AQ_N] = Int32(n)
    q[AQ_SEEDS] = Int32(seeds)
    q[AQ_MAXIMIZE] = Int32(1 if maximize else 0)
    q[AQ_SEED_LO] = (seed & UInt64(0xFFFFFFFF)).cast[DType.uint32]().cast[DType.int32]()
    q[AQ_SEED_HI] = (seed >> UInt64(32)).cast[DType.uint32]().cast[DType.int32]()
    q[AQ_FREE] = Int32(len(free))
    for k in range(len(free)):  # admission: the nodes that may move
        q[AQ_FREE + 1 + k] = Int32(free[k])
    return q^


def _start_matrix[DEVICE: Bool](r: SearchRun[DEVICE], call: SearchCall, n: Int, u: Int) raises:
    """scipy's P0: the caller's doubly stochastic matrix, the barycenter, or a random one."""
    if call.given(4):
        var shape = call.shape(4)
        if len(shape) != 2 or shape[0] != u or shape[1] != u:
            raise Error("ValueError: `P0` matrix must have shape m' x m', where m'=n-m")
        var P = call.array(4)
        for k in range(2 * u):  # admission: the sums of the rows, then of the columns
            var total = Float32(0)
            for j in range(u):  # admission: one of them
                var v = P[k * u + j] if k < u else P[j * u + k - u]
                if not (v >= Float32(0)):
                    raise Error("ValueError: `P0` matrix must be doubly stochastic")
                total = _nd_add(total, v)
            if not (opt_abs(_nd_sub(total, Float32(1))) <= Float32(1.0e-4)):
                raise Error("ValueError: `P0` matrix must be doubly stochastic")
        r.write(qap_p(n), P)
    elif call.q[unsafe_offset=S_OWN] == 1:
        # lane w996: the randomized start in units (optimize/qap_body.mojo `fq_random_unit`'s note): was one unit, one
        # device thread for a thousand scalings of the u x u matrix
        r.run[SU_FQ_RANDOM]((u * u + 3) // 4)
        r.run[SU_FQ_RANDOM_ROWS](u)
        for round in range(QAP_SINKHORN_ROUNDS):  # driver-loop: over the scalings (each reads the last)
            r.run[SU_FQ_SINK_COLS](u, u)
            r.run[SU_FQ_SINK_ROWS](u, u)
            r.run[SU_FQ_SINK_SETTLE](1, u)
            if (round + 1) % QAP_SINKHORN_POLL == 0 and r.words(AI_SETTLED, 1)[0] != Float32(0):
                break
        r.run[SU_FQ_RANDOM_MEAN](u * u)
    else:
        r.write(qap_p(n), List[Float32](length=u * u, fill=Float32(1) / Float32(u)))


def _widen(words: List[Float32], mut dst: List[Float64]):
    for k in range(len(dst)):  # the assignment's costs, binary64 as its body takes them (exact)
        dst[k] = Float64(words[k])


def _float_words(values: List[Int]) -> List[Float32]:
    var l = List[Float32](capacity=len(values))
    for k in range(len(values)):  # admission: the nodes
        l.append(Float32(values[k]))
    return l^


def _first_permutation(mut perm: List[Int], left: List[Int], right: List[Int], guess_a: List[Int], guess_b: List[Int],
                       n: Int, seed: UInt64) raises:
    """scipy's first permutation of '2opt': the matches, the guesses that do not fight them, the rest drawn."""
    var row = List[Bool](length=n, fill=False)
    var col = List[Bool](length=n, fill=False)
    for k in range(len(left)):  # admission: the matches
        row[left[k]] = True
        col[right[k]] = True
    for k in range(len(guess_a)):  # admission: the guesses
        if row[guess_a[k]] or col[guess_b[k]]:
            raise Error("ValueError: mojolearn.optimize.quadratic_assignment: partial_guess names a node that "
                        + "partial_match has already matched")
        perm[guess_a[k]] = guess_b[k]
        row[guess_a[k]] = True
        col[guess_b[k]] = True
    var free = List[Int]()
    for v in range(n):  # admission: the nodes of B left
        if not col[v]:
            free.append(v)
    var drawn = _shuffled(free, seed) if len(free) > 0 else free.copy()
    var at = 0
    for v in range(n):  # admission: the nodes of A left
        if not row[v]:
            perm[v] = drawn[at]
            at += 1


# ---------------------------------------------------------------- Bounds, LinearConstraint


def bounds_run(call: SearchCall) raises:
    """Arrays 0 lb, 1 ub: one number, or one a variable, broadcast together; keep_feasible, address 2 (int 84 of them),
    with them: the third column where one of them is true (lane w835)."""
    var n = 1
    var given = False
    for k in range(2):  # small-loop(the two sides)
        if call.given(k):
            var shape = call.shape(k)
            if len(shape) > 1:
                raise Error("ValueError: `lb`, `ub`, and `keep_feasible` must be broadcastable.")
            if len(shape) == 1:
                var count = shape[0]
                if given and count != 1 and n != 1 and count != n:
                    raise Error("ValueError: `lb`, `ub`, and `keep_feasible` must be broadcastable.")
                n = max(n, count)
                given = True
    var keep = List[Float64]()
    if call.a[unsafe_offset=2] != 0:
        keep = f5_lent[DType.float64](call.a[unsafe_offset=2], call.q[unsafe_offset=84])
        if len(keep) != 1 and n != 1 and len(keep) != n:
            raise Error("ValueError: `lb`, `ub`, and `keep_feasible` must be broadcastable.")
        n = max(n, len(keep))
    var cols = 2
    for j in range(len(keep)):  # admission: the variables
        if keep[j] != 0.0:
            cols = 3
    var l = List[Float32](length=cols * n, fill=Float32(0))
    for k in range(2):  # small-loop(the two sides)
        var none = -_nd_inf() if k == 0 else _nd_inf()
        var side = call.array(k) if call.given(k) else List[Float32](length=1, fill=none)
        for j in range(n):  # admission: the variables
            l[cols * j + k] = side[j if len(side) == n else 0]
    for j in range(n if cols == 3 else 0):  # admission: the variables
        l[3 * j + 2] = Float32(1.0) if keep[j if len(keep) == n else 0] != 0.0 else Float32(0.0)
    var shape: List[Int] = [n, cols]
    var fields = List[ResultArray]()
    fields.append(opt_put("bounds", l, 0, shape))
    opt_ran_on_cpu(fields, "the pairs are written out for minimize's bounds argument, which reads them on the host")
    f5_mint(fields^, call.result)


def _sparse_constraint_rows(call: SearchCall, m: Int, n: Int, sides: List[Float32], types: List[Float32]) raises:
    """`linear_constraint_run`'s answer of a sparse A (m, n): the same rows as a CSR matrix, a word that is 0 not stored."""
    var name = String("LinearConstraint")
    var held = sparse_admit_csr32(sparse_desc_read(call.a[unsafe_offset=0], m, n, name), name, True, False, False)
    var starts = f5_lent[DType.int32](held.block[0], m + 1)
    var columns = f5_lent[DType.int32](held.block[1], held.nnz)
    var values = f5_lent[DType.float32](held.block[2], held.nnz)
    _ = held^  # read through its addresses above
    var indptr: List[Int32] = [Int32(0)]
    var indices = List[Int32]()
    var data = List[Float32]()
    for i in range(m):  # admission: the rows
        var lo = sides[i]
        var hi = sides[m + i]
        for part in range(2):  # small-loop(a x >= lb or = lb, then -a x >= -ub)
            if part == 0 and not (lo > -_nd_inf()):
                continue
            if part == 1 and (not (hi < _nd_inf()) or lo == hi):
                continue
            if types[i] != Float32(0):
                indices.append(Int32(0))
                data.append(types[i])
            for e in range(Int(starts[i]), Int(starts[i + 1])):  # admission: one row's entries
                indices.append(columns[e] + Int32(1))
                data.append(values[e] if part == 0 else -values[e])
            var side = lo if part == 0 else -hi
            if side != Float32(0):
                indices.append(Int32(n + 1))
                data.append(side)
            indptr.append(Int32(len(indices)))
    var fields = List[ResultArray]()
    sparse_csr_fields(fields, len(indptr) - 1, n + 2, Int(indptr.unsafe_ptr()), Int(indices.unsafe_ptr()),
                      Int(data.unsafe_ptr()), MEMBER_F32, "constraints.")
    _ = len(indptr)  # read through their addresses above
    _ = len(indices)
    _ = len(data)
    opt_ran_on_cpu(fields, "each row is kept, split or left out by its two sides, for minimize's constraints argument, "
                   + "which reads them on the host")
    f5_mint(fields^, call.result)


def linear_constraint_run(call: SearchCall) raises:
    """Arrays 0 A, 1 lb, 2 ub: the rows minimize's `constraints` takes, [type | a | b], a x - b = 0 (type 0) or >= 0
    (type 1): one row for an equality or a one-sided inequality, two for a two-sided one, none for a row without
    sides; a sparse matrix of them for a sparse A. keep_feasible, address 3 (int 84 of them), one number or one a row of A: such a row's type is 2, an equality's
    -1 (optimize/words.mojo ROW_*)."""
    if not call.given(0):
        raise Error("TypeError: " + call.where + ": A is required")
    var sa = call.shape(0)
    if len(sa) < 1 or len(sa) > 2:
        raise Error("ValueError: `A` must have exactly two dimensions.")
    var n = sa[len(sa) - 1]
    var m = sa[0] if len(sa) == 2 else 1
    var sparse = (call.q[unsafe_offset=S_DTYPE] & SPARSE_LAYOUT_BIT) != 0
    var A = List[Float32]() if sparse else call.array(0)
    var sides = List[Float32](capacity=2 * m)
    for k in range(2):  # small-loop(the two sides)
        var none = -_nd_inf() if k == 0 else _nd_inf()
        var side = call.array(1 + k) if call.given(1 + k) else List[Float32](length=1, fill=none)
        if (len(side) != 1 and len(side) != m) or (call.given(1 + k) and len(call.shape(1 + k)) > 1):
            raise Error(_UNEVEN)
        for i in range(m):  # admission: the rows
            sides.append(side[i if len(side) == m else 0])
    var keep = f5_lent[DType.float64](call.a[unsafe_offset=3], call.q[unsafe_offset=84] if call.a[unsafe_offset=3] != 0 else 0)
    if call.a[unsafe_offset=3] != 0 and len(keep) != 1 and len(keep) != m:
        raise Error(_UNEVEN)
    var types = List[Float32](capacity=m)
    for i in range(m):  # admission: the rows' types
        var held = len(keep) > 0 and keep[i if len(keep) == m else 0] != 0.0
        if sides[i] == sides[m + i]:
            types.append(ROW_EQUAL_ASKED if held else ROW_EQUAL)
        else:
            types.append(ROW_LEAST_HELD if held else ROW_LEAST)
    if sparse:
        _sparse_constraint_rows(call, m, n, sides, types)
        return
    var l = List[Float32]()
    var rows = 0
    for i in range(m):  # admission: the rows
        var lo = sides[i]
        var hi = sides[m + i]
        for part in range(2):  # small-loop(a x >= lb or = lb, then -a x >= -ub)
            if part == 0 and not (lo > -_nd_inf()):
                continue
            if part == 1 and (not (hi < _nd_inf()) or lo == hi):
                continue
            l.append(types[i])
            for j in range(n):  # admission: one row
                l.append(A[i * n + j] if part == 0 else -A[i * n + j])
            l.append(lo if part == 0 else -hi)
            rows += 1
    var shape: List[Int] = [rows, n + 2]
    var fields = List[ResultArray]()
    fields.append(opt_put("constraints", l, 0, shape))
    opt_ran_on_cpu(fields, "each row is kept, split or left out by its two sides, for minimize's constraints argument, "
                   + "which reads them on the host")
    f5_mint(fields^, call.result)
