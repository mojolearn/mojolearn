# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""scipy.optimize's line_search, approx_fprime, check_grad, rosen and its derivatives, lsq_linear, quadratic_assignment,
Bounds and LinearConstraint behind the C interface (lane w750, 2026-12-23; scipy 1.18.1: _linesearch.py, _optimize.py,
_lsq/lsq_linear.py, _qap.py, _constraints.py), on the call's own column (optimize/search_run.mojo) over
optimize/tools_body.mojo and qap_body.mojo.

lsq_linear(method='trf') is the least-squares family's own trust-region reflective solve (optimize/lsq_body.mojo
`lsq_trf`) of the residual A x - b, written as a program of one matrix product; quadratic_assignment's 'faq' takes each
step's linear assignment from linear_sum_assignment's body (optimize/lsa_body.mojo). Both are host bodies: a GPU library
says so in a notice.

Bounds and LinearConstraint are VALUES: the arrays minimize takes as `bounds` and `constraints`.

THE REQUEST (optimize/search_request.mojo): each function states its words."""
from checks.numerics import _nd_add, _nd_inf, _nd_mul, _nd_nan, _nd_sub
from core.fn_f5_shared import f5_addr, f5_count, f5_field, f5_mint, f5_text_field
from core.host_finite_scan import host_all_finite_f32
from core.member_abi import MEMBER_I32
from core.member_notice_text import MEMBER_NOTICE_CATEGORY_RUNTIME
from core.result_store import ResultArray
from optimize.fn_shared import opt_put, opt_put_flag, opt_put_int, opt_put_one
from optimize.linalg_body import opt_abs, opt_sqrt
from optimize.lsa_body import lsa_min
from optimize.lsq_body import (
    LSQ_BAD_START, LSQ_EPS, LsqAnswer, LsqProblem, LsqSettings, LOSS_LINEAR, WEIGHT_NONE, lsq_active, lsq_at,
    lsq_make_feasible, lsq_trf,
)
from optimize.qap_body import (
    AI_COUNT_HI, AI_COUNT_LO, AI_LEN, AI_SETTLED, AQ_FREE, AQ_LEN, AQ_MAXIMIZE, AQ_N, AQ_SEEDS, AQ_SEED_HI,
    AQ_SEED_LO, QAP_STREAM, qap_gradient, qap_p, qap_rows, qap_state,
)
from optimize.search_cells import (
    SU_BOUNDED, SU_DIFFERENCE, SU_FQ_GRADIENT, SU_FQ_MOVE, SU_FQ_RANDOM, SU_FQ_SCORE, SU_FQ_SPREAD, SU_FQ_STEP,
    SU_FQ_STEP_ROW, SU_FQ_STEP_SPREAD, SU_LINE, SU_ROSEN, SU_SLOPE, SU_TWO_OPT,
)
from optimize.search_request import (
    LSQ_HOST_WHY, S_FUN, S_FUN2, S_METHOD, S_OWN, SEARCH_MOST, SearchCall, SearchNotes, SearchOptions, block_put,
    plan_slots, plan_values,
)
from optimize.search_run import SearchRun
from optimize.tools_body import (
    EQ_ALONG, EQ_COUNT, EQ_LEN, EQ_N, EQ_PLAN, EQ_SLOTS, LF_AMAX, LF_C1, LF_C2, LF_LEN, LF_OLDER, LF_VALUE, LI_CALLS,
    LI_LEN, LI_NEW, LI_OK, LI_OLD, LI_SLOPE, LI_STEP, LQ_BRACKETS, LQ_LEN, LQ_N, LQ_OLDER, LQ_PLAN, LQ_SLOPE, LQ_SLOTS,
    LQ_VALUE, LQ_X, ROSEN_HESSIAN, ROSEN_PRODUCT, ROSEN_VALUE, SI_COST, SI_FREE, SI_LEN, SI_NIT, SI_OPTIMALITY,
    SI_STATUS, SQ_BOUNDED, SQ_LEN, SQ_M, SQ_MAXITER, SQ_N, VQ_KIND, VQ_LEN, VQ_N, VQ_POINTS, bounded_scratch,
    difference_scratch, line_scratch,
)
from randstreams.stream import rs_normal_at, rs_permutation_at, rs_stream
from usermodel.arith import int_word
from usermodel.words import (
    UH_CONST, UH_D, UH_INST, UH_MAGIC, UH_NCONST, UH_NIN, UH_NINST, UH_OUT, UH_OUT_COLS, UH_OUT_ROWS, UH_OUTN,
    UH_SLOTS, UH_VERSION, UH_WORDS, UI_A, UI_B, UI_C, UI_DST, UI_K, UI_OP, UI_R, UI_SAC, UI_SAR, UI_SBC, UI_SBR,
    UI_WORDS, UM_MAGIC, UM_VERSION, UO_MATMUL, uh_in_size, uh_in_slot,
)

#: the forward difference's step when none is given: 2^-11.5, the square root of float32's epsilon (scipy's 1.49e-8 is
#: float64's: a float32 does not change by it)
comptime DIFFERENCE_STEP = Float32(3.4526698300124393e-04)
comptime CHECK_STREAM = UInt64(0xD5000000) << UInt64(32)


def _vector(n: Int) -> List[Int]:
    return List[Int](length=1, fill=n)


def _point(call: SearchCall, k: Int, name: String) raises -> List[Float32]:
    """Array k, one point."""
    if not call.given(k):
        raise Error("TypeError: " + call.where + ": " + name + " is required")
    if len(call.shape(k)) > 1:
        raise call.refuse(name + " must have at most 1 dimension")
    var x = call.array(k)
    if len(x) < 1:
        raise call.refuse(name + " is empty")
    return x^


# ---------------------------------------------------------------- line_search


def line_search_run[DEVICE: Bool](call: SearchCall) raises:
    """Arrays 0 xk, 1 pk, 2 gfk; ints 84 old_fval given, 85 old_old_fval given, 86 maxiter; floats 0 c1, 1 c2, 2 amax
    (0: None), 3 old_fval, 4 old_old_fval."""
    var x = _point(call, 0, "xk")
    var p = _point(call, 1, "pk")
    var n = len(x)
    if len(p) != n:
        raise call.refuse("pk must have the length of xk")
    var c1 = call.f[0]
    var c2 = call.f[1]
    if not (0.0 < c1 and c1 < c2 and c2 < 1.0):
        raise Error("ValueError: 'c1' and 'c2' do not satisfy '0 < c1 < c2 < 1'.")
    if not (call.f[2] >= 0.0):
        raise call.refuse("amax must be positive, got " + String(call.f[2]))
    var maxiter = call.q[S_OWN + 2]
    if maxiter < 1 or maxiter > 100:
        raise call.refuse("maxiter must be in [1, 100], got " + String(maxiter))
    var plan = call.objective(S_FUN, "f", n)
    var a = List[Float32](length=LF_LEN, fill=Float32(0))
    a[LF_C1] = Float32(c1)
    a[LF_C2] = Float32(c2)
    a[LF_AMAX] = Float32(call.f[2])
    a[LF_VALUE] = Float32(call.f[3])
    a[LF_OLDER] = Float32(call.f[4])
    var q = List[Int32](length=LQ_LEN, fill=Int32(0))
    q[LQ_X] = Int32(block_put(a, x))
    _ = block_put(a, p)
    if call.given(2):
        var g = _point(call, 2, "gfk")
        if len(g) != n:
            raise call.refuse("gfk must have the length of xk")
        _ = block_put(a, g)
        q[LQ_SLOPE] = Int32(1)
    q[LQ_PLAN] = Int32(block_put(a, plan))
    q[LQ_N] = Int32(n)
    q[LQ_SLOTS] = Int32(plan_slots(plan))
    q[LQ_VALUE] = Int32(call.q[S_OWN])
    q[LQ_OLDER] = Int32(call.q[S_OWN + 1])
    q[LQ_BRACKETS] = Int32(maxiter)
    var r = SearchRun[DEVICE](a^, q^, LI_LEN + n, line_scratch(n, plan_slots(plan)), 1, 40 * len(plan))
    r.run[SU_LINE](1)
    var words = r.words(0, LI_LEN + n)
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


def _differences[DEVICE: Bool](x: List[Float32], steps: List[Float32], along: List[Float32],
                               plan: List[Float32]) raises -> List[Float32]:
    """The forward-difference Jacobian by columns, or the one difference along `along` (when not empty)."""
    var n = len(x)
    var a = x.copy()
    _ = block_put(a, steps)
    var q = List[Int32](length=EQ_LEN, fill=Int32(0))
    var units = n
    if len(along) > 0:
        q[EQ_ALONG] = Int32(block_put(a, along))
        units = 1
    var count = plan_values(plan)
    q[EQ_N] = Int32(n)
    q[EQ_PLAN] = Int32(block_put(a, plan))
    q[EQ_SLOTS] = Int32(plan_slots(plan))
    q[EQ_COUNT] = Int32(count)
    var r = SearchRun[DEVICE](a^, q^, units * count, difference_scratch(n, plan_slots(plan), count), units,
                              2 * len(plan))
    r.run[SU_DIFFERENCE](units)
    return r.words(0, units * count)


def approx_fprime_run[DEVICE: Bool](call: SearchCall) raises:
    """Arrays 0 xk, 1 epsilon."""
    var x = _point(call, 0, "xk")
    var n = len(x)
    var plan = call.program(S_FUN, "f")
    call.variables(plan, "f", n)
    var m = plan_values(plan)
    var J = _differences[DEVICE](x, _steps(call, 1, n), List[Float32](), plan)
    var fields = List[ResultArray]()
    if m == 1:
        fields.append(opt_put("jac", J, 0, _vector(n)))
    else:
        var rows = List[Float32](capacity=m * n)
        for i in range(m):  # PACK: the Jacobian by rows, as scipy's
            for k in range(n):  # PACK: one row
                rows.append(J[k * m + i])
        var shape: List[Int] = [m, n]
        fields.append(opt_put("jac", rows, 0, shape))
    f5_mint(fields^, call.result)


def check_grad_run[DEVICE: Bool](call: SearchCall) raises:
    """Arrays 0 x0, 1 epsilon; ints 73 grad (0: func's own derivative), 84 direction (0 'all', 1 'random')."""
    var x = _point(call, 0, "x0")
    var n = len(x)
    var plan = call.objective(S_FUN, "func", n)
    var slope = plan.copy()
    if call.q[S_FUN2] != 0:
        slope = call.program(S_FUN2, "grad")
        call.variables(slope, "grad", n)
        if plan_values(slope) != n:
            raise call.refuse("the program of grad must answer " + String(n) + " values, one a variable; it answers "
                              + String(plan_values(slope)))
        if n == 1:
            slope = call.objective(S_FUN2, "grad", 1)
    var a = x.copy()
    var q = List[Int32](length=EQ_LEN, fill=Int32(0))
    q[EQ_N] = Int32(n)
    q[EQ_PLAN] = Int32(block_put(a, slope))
    q[EQ_SLOTS] = Int32(plan_slots(slope))
    # slope_unit reads 1 as "differentiate it": a program of the gradient says how many values it answers, 0 for one
    q[EQ_COUNT] = Int32(1 if call.q[S_FUN2] == 0 else (n if n > 1 else 0))
    var r = SearchRun[DEVICE](a^, q^, n, 2 * plan_slots(slope), 1, 2 * len(slope))
    r.run[SU_SLOPE](1)
    var g = r.words(0, n)
    var steps = _steps(call, 1, n)
    var total = Float32(0)
    if call.q[S_OWN] == 0:
        var d = _differences[DEVICE](x, steps, List[Float32](), plan)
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
        total = opt_abs(_nd_sub(along, _differences[DEVICE](x, steps, v, plan)[0]))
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
    var a = call.array(0)
    if kind == ROSEN_PRODUCT:
        var p = _point(call, 1, "p")
        if len(p) != n:
            raise call.refuse("p must have the length of x")
        _ = block_put(a, p)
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
    var r = SearchRun[DEVICE](a^, q^, words, 2 * n, units, 20 * n)
    r.run[SU_ROSEN](units)
    var fields = List[ResultArray]()
    var name = String("der")
    if kind == ROSEN_VALUE:
        name = String("f")
    elif kind == ROSEN_HESSIAN:
        name = String("hess")
    elif kind == ROSEN_PRODUCT:
        name = String("v")
    fields.append(opt_put(name, r.words(0, words), 0, out_shape))
    f5_mint(fields^, call.result)


# ---------------------------------------------------------------- lsq_linear


def _product_program(A: List[Float32], m: Int, n: Int) -> List[Float32]:
    """The plan of x -> A x (usermodel/words.mojo): one input of n words, one matrix product, A's words by rows its
    constants."""
    var head = UH_WORDS + 2
    var consts = head + UI_WORDS
    var p = List[Float32](length=consts + m * n, fill=Float32(0))
    p[UH_MAGIC] = int_word(UM_MAGIC)
    p[UH_VERSION] = int_word(UM_VERSION)
    p[UH_NINST] = int_word(1)
    p[UH_SLOTS] = int_word(n + m)
    p[UH_D] = int_word(n)
    p[UH_NIN] = int_word(1)
    p[UH_INST] = int_word(head)
    p[UH_CONST] = int_word(consts)
    p[UH_NCONST] = int_word(m * n)
    p[UH_OUT] = int_word(n)
    p[UH_OUTN] = int_word(m)
    p[UH_OUT_ROWS] = int_word(m)
    p[UH_OUT_COLS] = int_word(1)
    p[uh_in_size(0)] = int_word(n)
    p[uh_in_slot(0)] = int_word(0)
    p[head + UI_OP] = int_word(UO_MATMUL)
    p[head + UI_DST] = int_word(n)
    p[head + UI_A] = int_word(-1)    # constant word 0
    p[head + UI_B] = int_word(0)
    p[head + UI_R] = int_word(m)
    p[head + UI_C] = int_word(1)
    p[head + UI_K] = int_word(n)
    p[head + UI_SAR] = int_word(n)
    p[head + UI_SAC] = int_word(1)
    p[head + UI_SBR] = int_word(1)
    p[head + UI_SBC] = int_word(1)
    for k in range(m * n):  # admission: the matrix's words
        p[consts + k] = A[k]
    return p^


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


def lsq_linear_run[DEVICE: Bool](call: SearchCall) raises:
    """Arrays 0 A, 1 b, 2 lb, 3 ub; ints 77 the method (0 'trf', 1 'bvls'), 84 max_iter (-1: None); float 0 tol."""
    if not call.given(0) or not call.given(1):
        raise Error("TypeError: " + call.where + ": A and b are required")
    var sa = call.shape(0)
    if len(sa) > 2:
        raise Error("ValueError: `A` must have at most 2 dimensions.")
    var n = sa[len(sa) - 1] if len(sa) > 0 else 1
    var m = sa[0] if len(sa) == 2 else 1
    var maxiter = call.q[S_OWN]
    if maxiter == 0 or maxiter < -1:
        raise Error("ValueError: `max_iter` must be None or positive integer.")
    if len(call.shape(1)) > 1:
        raise Error("ValueError: `b` must have at most 1 dimension.")
    var b = call.array(1)
    if len(b) != m:
        raise Error("ValueError: Inconsistent shapes between `A` and `b`.")
    if m < 1 or n < 1:
        raise call.refuse("A is empty")
    var A = call.array(0)
    if not host_all_finite_f32(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(A.unsafe_ptr())), m * n
                               ) or not host_all_finite_f32(MutPointer[Float32, MutUntrackedOrigin](
                                   unsafe_from_address=Int(b.unsafe_ptr())), m):
        raise Error("ValueError: array must not contain infs or NaNs")
    var limits = List[Float32](capacity=2 * n)
    _linear_sides(call, 2, n, -_nd_inf(), limits)
    _linear_sides(call, 3, n, _nd_inf(), limits)
    for j in range(n):  # admission: the bounds, in order
        if not (limits[j] < limits[n + j]):
            raise Error("ValueError: Each lower bound must be strictly less than each upper bound.")
    var tol = call.f[0]
    if not (tol >= 0.0):
        raise call.refuse("tol must be nonnegative, got " + String(tol))
    var trf = call.q[S_METHOD] == 0
    var a = List[Float32](length=1, fill=Float32(tol))
    for k in range(n):  # admission: the matrix by columns
        for i in range(m):  # admission: one column
            a.append(A[i * n + k])
    _ = block_put(a, b)
    _ = block_put(a, limits)
    var q = List[Int32](length=SQ_LEN, fill=Int32(0))
    q[SQ_M] = Int32(m)
    q[SQ_N] = Int32(n)
    q[SQ_MAXITER] = Int32(maxiter)
    q[SQ_BOUNDED] = Int32(0 if trf else 1)
    var state = 3 * n + m + SI_LEN
    var r = SearchRun[DEVICE](a^, q^, state, bounded_scratch(m, n), 1, m * n * n)
    r.run[SU_BOUNDED](1)
    var s = r.words(0, state)
    var info = 3 * n + m
    var x = List[Float32](capacity=n)
    var free = List[Float32](capacity=n)
    var active = f5_field("active_mask", MEMBER_I32, _vector(n), True)
    var held = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=f5_addr(active))
    for j in range(n):  # PACK: the variables
        x.append(s[j])
        free.append(s[n + j])
        held[j] = Int32(Int(s[2 * n + m + j]))
    var residual = List[Float32](capacity=m)
    for i in range(m):  # PACK: the rows
        residual.append(s[2 * n + i])
    var cost = s[info + SI_COST]
    var optimality = s[info + SI_OPTIMALITY]
    var nit = Int(s[info + SI_NIT])
    var status = Int(s[info + SI_STATUS])
    var notes = SearchNotes()
    if trf and s[info + SI_FREE] == Float32(0):
        var start = List[Float32](capacity=n)
        for j in range(n):  # admission: the free solution put inside the bounds
            start.append(min(max(free[j], limits[j]), limits[n + j]))
        lsq_make_feasible(lsq_at(Int(start.unsafe_ptr())), lsq_at(Int(limits.unsafe_ptr())),
                          lsq_at(Int(limits.unsafe_ptr())) + n, n, False)
        var small = max(Float32(tol), LSQ_EPS)
        var problem = LsqProblem(_product_program(A, m, n), b.copy(), List[Float32](length=1, fill=Float32(1)),
                                 WEIGHT_NONE)
        var ans = LsqAnswer(start^, m)
        lsq_trf(problem, ans, LsqSettings(small, small, small, LOSS_LINEAR, Float32(1), False,
                                          maxiter if maxiter > 0 else 100), List[Float32](length=n, fill=Float32(1)),
                limits, True)
        if ans.status == LSQ_BAD_START:
            raise Error("ValueError: Residuals are not finite in the initial point.")
        lsq_active(lsq_at(Int(ans.x.unsafe_ptr())), lsq_at(Int(limits.unsafe_ptr())),
                   lsq_at(Int(limits.unsafe_ptr())) + n, n, small, held)
        _ = len(limits)
        x = ans.x.copy()
        residual = ans.r.copy()
        cost = ans.cost
        optimality = ans.optimality
        nit = ans.njev
        # least_squares' codes: 1 gtol, 2 ftol, 3 xtol, 4 both
        status = ans.status if ans.status < 2 else 2
        notes.on_host[DEVICE](call, "the trust-region reflective solve", LSQ_HOST_WHY)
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
    notes.mint(fields^, call.result)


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
    var src = call.array(k)
    var seen = List[Bool](length=2 * n, fill=False)
    for r in range(rows):  # admission: the pairs
        for side in range(2):  # small-loop(the two nodes)
            var v = Int(src[2 * r + side])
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
    var faq = call.q[S_METHOD] == 0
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
    elif call.given(4) or call.q[S_OWN] != 0:
        raise call.refuse("P0 and init are options of method='faq'")
    o.finish(notes)
    var A = call.array(0)
    var B = call.array(1)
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
        var a = List[Float32](length=1 + 2 * n * n, fill=Float32(tol))
        for i in range(n):  # admission: both matrices in the new order
            for j in range(n):  # admission: one row
                a[1 + i * n + j] = A[order_a[i] * n + order_a[j]]
                a[1 + n * n + i * n + j] = B[order_b[i] * n + order_b[j]]
        var r = SearchRun[DEVICE](a^, _qap_words(n, seeds, maximize, seed, List[Int]()), qap_state(n, u), 2 * u, n * n, n)
        _start_matrix(r, call, n, u)
        var cost = List[Float64](length=u * u, fill=0.0)
        var rows = List[Int]()
        var cols = List[Int]()
        for _ in range(maxiter):  # driver-loop: over Frank and Wolfe's steps (each reads the last)
            nit += 1
            r.run[SU_FQ_SPREAD](n * n)
            r.run[SU_FQ_GRADIENT](u * u)
            _widen(r.words(qap_gradient(n, u), u * u), cost)
            lsa_min(Int(cost.unsafe_ptr()), u, u, maximize, rows, cols)
            r.write(AI_LEN, _float_words(cols))
            r.run[SU_FQ_STEP_SPREAD](u * u)
            r.run[SU_FQ_STEP_ROW](u)
            r.run[SU_FQ_STEP](1)
            r.run[SU_FQ_MOVE](u * u)
            if r.words(AI_SETTLED, 1)[0] != Float32(0):
                break
        _widen(r.words(qap_p(n), u * u), cost)
        lsa_min(Int(cost.unsafe_ptr()), u, u, True, rows, cols)
        _ = len(cost)
        var held = List[Float32](capacity=n)
        for k in range(n):  # PACK: the assignment in the new order
            held.append(Float32(k if k < seeds else seeds + cols[k - seeds]))
            perm[order_a[k]] = order_b[Int(held[k])]
        r.write(AI_LEN, held)
        fun = _score(r, n, u)
        notes.on_host[DEVICE](call, "the linear assignment of each step",
                              "linear_sum_assignment augments one row after another")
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
        _ = block_put(a, A)
        _ = block_put(a, B)
        var r = SearchRun[DEVICE](a^, _qap_words(n, 0, maximize, seed, free), qap_state(n, n), 1, n, n)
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
        dst[k] = Int32(perm[k])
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
    elif call.q[S_OWN] == 1:
        r.run[SU_FQ_RANDOM](1)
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
    """Arrays 0 lb, 1 ub: one number, or one a variable, broadcast together."""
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
    var l = List[Float32](length=2 * n, fill=Float32(0))
    for k in range(2):  # small-loop(the two sides)
        var none = -_nd_inf() if k == 0 else _nd_inf()
        var side = call.array(k) if call.given(k) else List[Float32](length=1, fill=none)
        for j in range(n):  # admission: the variables
            l[2 * j + k] = side[j if len(side) == n else 0]
    var shape: List[Int] = [n, 2]
    var fields = List[ResultArray]()
    fields.append(opt_put("bounds", l, 0, shape))
    f5_mint(fields^, call.result)


def linear_constraint_run(call: SearchCall) raises:
    """Arrays 0 A, 1 lb, 2 ub: the rows minimize's `constraints` takes, [type | a | b], a x - b = 0 (type 0) or >= 0
    (type 1): one row for an equality or a one-sided inequality, two for a two-sided one, none for a row without
    sides."""
    if not call.given(0):
        raise Error("TypeError: " + call.where + ": A is required")
    var sa = call.shape(0)
    if len(sa) < 1 or len(sa) > 2:
        raise Error("ValueError: `A` must have exactly two dimensions.")
    var n = sa[len(sa) - 1]
    var m = sa[0] if len(sa) == 2 else 1
    var A = call.array(0)
    var sides = List[Float32](capacity=2 * m)
    for k in range(2):  # small-loop(the two sides)
        var none = -_nd_inf() if k == 0 else _nd_inf()
        var side = call.array(1 + k) if call.given(1 + k) else List[Float32](length=1, fill=none)
        if len(side) != 1 and len(side) != m:
            raise Error("ValueError: `lb` and `ub` must be broadcastable to shape `A.shape[0:1]`")
        for i in range(m):  # admission: the rows
            sides.append(side[i if len(side) == m else 0])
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
            l.append(Float32(0) if lo == hi else Float32(1))
            for j in range(n):  # admission: one row
                l.append(A[i * n + j] if part == 0 else -A[i * n + j])
            l.append(lo if part == 0 else -hi)
            rows += 1
    var shape: List[Int] = [rows, n + 2]
    var fields = List[ResultArray]()
    fields.append(opt_put("constraints", l, 0, shape))
    f5_mint(fields^, call.result)
