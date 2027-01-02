# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CALLS OF A SPREAD INTEGRATION (lane S11, 2027-01-01): integrate.solve_ivp with a linear part, a sparse or matrix-free linear solver, a
sparse mass or a method that treats the parts of the equation apart; integrate.solve_ivp_vjp, its gradient; and
integrate.forward_sensitivity with one of those. This file reads and admits the request, lowers the programs and lays out the StiffAsk
(core/stiff_ask.mojo) that the stiff unit answers (stiff/seam_stiff.mojo); no step is compiled here.

THE REQUEST is solve_ivp's (optimize/ivp_fn_entry.mojo), and in its free words:
  addresses 12 linear, 13 mass, 14 M
  ints  57, 58, 60, 61  the dtype words of jac_sparsity, linear, mass and M (uint32: a linear operator's words)
        62, 63, 64  the rows of linear, mass and M (an operator's: its words); 6, 7 the ranks of linear and mass; 68 the columns of every matrix
        65  the handle of fun_implicit (0: none)   (66 and 69 are solve_ivp's reset and event_times, 70 its dtype and
        forward_sensitivity's: lanes S5 and S10)
  floats 8 linear_solver (0 None, then SOLVE_* + 1), 9 preconditioner (0 None, 1 'jacobi', 2 'ilu'), 10 contour_points (0 None)
of solve_ivp_vjp also addresses 4 grad_y and 5 grad_dy, their ranks in ints 4 and 5, their extents from ints 40 and 48 and their dtype words in
ints 73 and 74, int 71 wrt (forward_sensitivity's: 0 y0 and args, 1 y0, 2 args) and int 85 matrix_gradients.

A SPARSE jac_sparsity comes here by the caller's own word (`stiff_asked`); a dense one stays with the dense steppers.

OWED A/B (lane S11a): -D MOJOLEARN_STIFF_FAST_SPREAD_DENSE_STRUCTURE, default off. With it 'BDF' or 'Radau' with a dense jac_sparsity of few
places and nothing else of the above comes here too, which changes the steps of a call that exists, so a machine decides it. THE COUNT: one
state's dense step runs on one thread. A Newton iteration multiplies by the inverse, n^2 operations, and the inverse, 2 n^3, is made about
every third step of three iterations: n^2 + 2 n^3 / 9 an iteration. A spread iteration is some 30 launches whatever n is, and its ninth of a
sparse factorization, a launch or two for each of the log2 n levels of the elimination tree with a wait each, as much again: 60 launches of 10
microseconds, which a thread at 10^9 operations a second spends on 6 x 10^5 (`_dense_costs_more`: from n = 138 on). A graph with more than
a sixteenth of its places filled does not keep sparse factors. A batch, events, dense output, jac and the steps a recording node keeps are
the dense steppers' alone.

CARE: a call that gives none of this pays ten compares, once, and no pass over an array. State: none."""
from std.sys import is_defined
from core.device_write import on_device
from core.fn_f5_shared import F5FloatPtr, F5IntPtr, f5_count, f5_floats, f5_ints, f5_mint, f5_shape_text
from core.member_dtypes import MEMBER_U32
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_USER
from core.pinned_scalar import pk_log
from core.result_array import result_notices_append
from core.result_store import ResultArray
from core.sparse_admit import SPARSE_LAYOUT_BIT
from core.sparse_coo_csr_impl import sparse_dense_row_counts
from optimize.asked_programs import GivenProgram
from optimize.fn_shared import opt_objective_record, opt_shape
from optimize.ivp_lent import StepperGiven
from optimize.lent_parts import I_DTYPE
from optimize.stepper_answer import stepper_finite, stepper_first_step, stepper_one_rtol, stepper_rtol_floor, stepper_span
from optimize.stepper_call import STEPPER_FLOAT64, stepper_checked, stepper_times, stepper_tolerance, stepper_wrong
from optimize.words import IVJ_EXACT
from pkpd.codes import PK_METHOD_BDF, PK_METHOD_RADAU
from pkpd.width_steps import onumber, oword
from core.stiff_ask import (
    SOLVE_AUTO, SOLVE_CG, SOLVE_SPARSE, STIFF_ARK, STIFF_BDF, STIFF_ETDRK4, STIFF_EULER, STIFF_PRE_GIVEN, STIFF_PRE_NONE, STIFF_RADAU,
    StiffAsk, StiffMatrix,
)
from stiff.seam_stiff import seam_stiff
from usermodel.lower import um_plan_header, um_pull_plan, um_widen_plan
from usermodel.words import UH_OUTN

comptime OPTIMIZE_FN_SOLVE_IVP_VJP = 35
comptime _ADDRESSES = 18  # the request's (optimize/optimize_fn_entry.mojo)

#: the words of `method` that only a spread integration has (the schema's spellings)
comptime IVP_METHOD_ARK = 20
comptime IVP_METHOD_EULER = 21
comptime IVP_METHOD_ETDRK4 = 22

comptime _A_RTOL = 8
comptime _A_ATOL = 9
comptime _A_SPARSITY = 6
comptime _A_LINEAR = 12
comptime _A_MASS = 13
comptime _A_GIVEN = 14
comptime _A_GRAD = 4
comptime _A_GRAD_SLOPES = 5
comptime _A_EVENT_TIMES = 7  # lane S5: of solve_ivp and forward_sensitivity
comptime _I_RESET = 66
comptime _I_WORD = 70        # lane S10: solve_ivp's dtype
comptime _I_LINEAR_RANK = 6
comptime _I_MASS_RANK = 7
comptime _I_WRT = 71
comptime _I_FUN = 72
comptime _I_EVENTS = 73
comptime _I_GRAD_DTYPE = 73
comptime _I_GRAD_SLOPES_DTYPE = 74
comptime _I_STORED = 85
comptime _I_JAC_FORM = 75
comptime _I_FIRST_GIVEN = 76
comptime _I_RTOL = 77
comptime _I_ATOL = 78
comptime _I_METHOD = 79
comptime _I_RTOL_COUNT = 80
comptime _I_ATOL_COUNT = 81
comptime _I_KEPT = 84
comptime _I_DENSE = 85
comptime _I_IMPLICIT = 65
comptime _I_COLUMNS = 68
comptime _I_SPARSITY_ROWS = 67
comptime _I_SPARSITY_DTYPE = 57
comptime _F_FIRST = 0
comptime _F_MAX = 1
comptime _F_RTOL = 2
comptime _F_ATOL = 3
comptime _F_LBAND = 4
comptime _F_SOLVER = 8
comptime _F_PRE = 9
comptime _F_CONTOUR = 10

#: module note OWED A/B
comptime STIFF_SPREAD_DENSE_STRUCTURE = is_defined["MOJOLEARN_STIFF_FAST_SPREAD_DENSE_STRUCTURE"]()
comptime _SPREAD_WORK = 600000
comptime _SPARSE_PART = 16


def _dense_costs_more(n: Int) -> Bool:
    """The module note's count of a Newton iteration, in operations of one thread."""
    return n * n + 2 * n * n * n // 9 > _SPREAD_WORK


def _few_places(address: Int, n: Int) -> Bool:
    """Whether the n x n array has at most a _SPARSE_PART-th of its numbers not 0: one pass over it, across the cores."""
    var offsets = List[Int32](length=n + 1, fill=Int32(0))
    var stored = sparse_dense_row_counts(n, n, address, Int(offsets.unsafe_ptr()))
    _ = len(offsets)  # written through its address above
    return stored * _SPARSE_PART <= n * n


def stiff_named(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr) -> Bool:
    """Whether the call gives one of the arguments or methods that only a spread integration has."""
    return (a[unsafe_offset=_A_LINEAR] != 0 or a[unsafe_offset=_A_MASS] != 0 or a[unsafe_offset=_A_GIVEN] != 0
            or q[unsafe_offset=_I_IMPLICIT] != 0 or f[unsafe_offset=_F_SOLVER] != 0.0 or f[unsafe_offset=_F_PRE] != 0.0
            or f[unsafe_offset=_F_CONTOUR] != 0.0 or q[unsafe_offset=_I_METHOD] >= IVP_METHOD_ARK)


def stiff_asked(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr) raises -> Bool:
    """Whether solve_ivp's call is a spread integration's (module note WHEN)."""
    if stiff_named(a, q, f):
        return True
    if a[unsafe_offset=_A_SPARSITY] == 0:
        return False
    var method = q[unsafe_offset=_I_METHOD]
    if (method != PK_METHOD_BDF and method != PK_METHOD_RADAU) or q[unsafe_offset=_I_JAC_FORM] != IVJ_EXACT:
        return False
    if (q[unsafe_offset=_I_SPARSITY_DTYPE] & SPARSE_LAYOUT_BIT) != 0:
        return True
    comptime if STIFF_SPREAD_DENSE_STRUCTURE:
        var shape = opt_shape(q, 0) if a[unsafe_offset=0] != 0 else List[Int]()
        if len(shape) != 1 or not _dense_costs_more(shape[0]) or q[unsafe_offset=_I_EVENTS] != 0 or q[unsafe_offset=_I_DENSE] != 0:
            return False
        var n = shape[0]
        return (q[unsafe_offset=_I_KEPT] == 0 and q[unsafe_offset=_I_SPARSITY_ROWS] == n and q[unsafe_offset=_I_COLUMNS] == n
                and _few_places(a[unsafe_offset=_A_SPARSITY], n))
    else:
        return False


def _matrix(a: F5IntPtr, q: F5IntPtr, address: Int, dtype_at: Int, rows_at: Int, n: Int, name: String, where: String,
            rank: Int = 2) raises -> StiffMatrix:
    """One of the call's (n, n) arguments. `rank`: the caller's array's, which an array without a second axis does not say in its columns."""
    if a[unsafe_offset=address] == 0:
        return StiffMatrix()
    var dtype = q[unsafe_offset=dtype_at]
    var rows = q[unsafe_offset=rows_at]
    if dtype == MEMBER_U32:
        return StiffMatrix(a[unsafe_offset=address], dtype, rows)
    if (dtype & SPARSE_LAYOUT_BIT) == 0 and rank != 2:
        raise Error("ValueError: " + where + ": " + name + " must have shape (" + String(n) + ", " + String(n) + "), a row and a column a component of y0, got ("
                    + String(rows) + ",)")
    if rows != n or q[unsafe_offset=_I_COLUMNS] != n:
        raise Error("ValueError: " + where + ": " + name + " must have shape (" + String(n) + ", " + String(n) + "), a row and a column a component of y0, got ("
                    + String(rows) + ", " + String(q[unsafe_offset=_I_COLUMNS]) + ")")
    return StiffMatrix(a[unsafe_offset=address], dtype, 0)


def _plan(handle: Int, name: String, n: Int, nargs: Int, where: String, double: Bool, mut wide: List[UInt64]) raises -> List[Float32]:
    """A program of the call, its inputs and its answer checked; in `wide` its plan with the numbers as they were written, of a float64 call
    (`double`)."""
    var given = GivenProgram(handle)
    if given.asks():
        raise Error("ValueError: " + where + ": the program of " + name + " calls functions of the library: one large state is integrated by programs of "
                    + "elementwise operations, sums and matrix products")
    var plan = stepper_checked(given.take(where, stepper_wrong(name)), name, n, nargs, where, False)
    if um_plan_header(plan, UH_OUTN) != n:
        raise Error("ValueError: " + where + ": the program of " + name + " answers " + String(um_plan_header(plan, UH_OUTN)) + " values; dy/dt has the "
                    + String(n) + " of y0")
    if double:
        wide = um_widen_plan(plan, given.wide)
    return plan^


def _no_resets(a: F5IntPtr, q: F5IntPtr, where: String) raises:
    """reset and event_times of solve_ivp and forward_sensitivity (lane S5a), which optimize/hybrid_body.mojo's loop serves, refused here. (Of
    solve_ivp_vjp, which has neither, the two words are not read.)"""
    if q[unsafe_offset=_I_RESET] != 0 or a[unsafe_offset=_A_EVENT_TIMES] != 0:
        raise Error("ValueError: " + where + ": reset and event_times are answered by the dense steps alone: with linear, mass, M, fun_implicit, "
                    + "linear_solver, preconditioner or a sparse jac_sparsity the state is not reset; integrate from one reset to the next by a call "
                    + "each, or give none of those")


def _numbers[W: DType, //](words: List[Scalar[W]]) -> List[Float64]:
    """The numbers the words hold: the ask's own form of them (core/stiff_ask.mojo THE WORD)."""
    var made = List[Float64](capacity=len(words))
    for k in range(len(words)):  # admission: the times, or atol
        made.append(onumber(words[k]))
    return made^


def _asked[W: DType = DType.float32](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, where: String, grad: Bool, slopes: Int) raises -> StiffAsk:
    """The request read, in solve_ivp's order of refusals, then the programs. W: the integration's word, y0's and args' here."""
    if a[unsafe_offset=0] == 0 or a[unsafe_offset=1] == 0:
        raise Error("TypeError: " + where + ": t_span and y0 are required")
    var word = q[unsafe_offset=_I_METHOD]
    var method = -1
    if word == PK_METHOD_BDF:
        method = STIFF_BDF
    elif word == PK_METHOD_RADAU:
        method = STIFF_RADAU
    elif word == IVP_METHOD_ARK:
        method = STIFF_ARK
    elif word == IVP_METHOD_EULER:
        method = STIFF_EULER
    elif word == IVP_METHOD_ETDRK4:
        method = STIFF_ETDRK4
    if method < 0 or (slopes > 0 and method != STIFF_BDF):
        raise Error("ValueError: " + where + ": linear, mass, M, fun_implicit, linear_solver, preconditioner and contour_points belong to an implicit "
                    + "step: " + ("method='BDF' has it here" if slopes > 0 else "use method='BDF', 'Radau', 'ARK324L2SA', 'ExponentialEuler' or 'ETDRK4'"))
    var exponential = method == STIFF_EULER or method == STIFF_ETDRK4
    var clock = stepper_span[W](a[unsafe_offset=1], opt_shape(q, 1), where)
    var shape = opt_shape(q, 0)
    if len(shape) != 1 and len(shape) != 2:
        raise Error("ValueError: `y0` must be 1-dimensional.")
    var n = shape[len(shape) - 1]
    var B = shape[0] if len(shape) == 2 else 1
    if B < 1 or n < 1:
        raise Error("ValueError: " + where + ": y0 is empty")
    var ask = StiffAsk(method, n, B * (1 + slopes))
    ask.wide = W == DType.uint64
    ask.points = B
    ask.slopes = slopes
    ask.is_batch = len(shape) == 2
    ask.t0 = clock.t0
    ask.tf = clock.tf
    ask.y0 = a[unsafe_offset=0]
    ask.y0_there = on_device(q[unsafe_offset=I_DTYPE])
    if a[unsafe_offset=2] != 0:
        ask.times = _numbers(stepper_times[W](f5_floats(a[unsafe_offset=2]), opt_shape(q, 2), clock.t0, clock.tf))
        ask.t_eval = a[unsafe_offset=2]
    if not stepper_finite[W](ask.y0, B * n, ask.y0_there):
        raise Error("ValueError: All components of the initial state `y0` must be finite.")
    if not grad and slopes == 0:
        if q[unsafe_offset=_I_EVENTS] != 0 or q[unsafe_offset=_I_DENSE] != 0:
            raise Error("ValueError: " + where + ": events and dense_output are answered by the dense steps alone: give t_eval, and neither linear, mass, "
                        + "linear_solver nor a sparse jac_sparsity")
    if not grad:
        _no_resets(a, q, where)
    if ask.is_batch and ask.t_eval == 0:
        raise Error("ValueError: " + where + ": a batch of large states takes one sequence of steps, answered at t_eval: give it")
    if q[unsafe_offset=_I_JAC_FORM] != IVJ_EXACT:
        raise Error("ValueError: " + where + ": jac is a dense matrix, which a sparse or matrix-free step does not make: the program of fun is "
                    + "differentiated exactly; give jac_sparsity for the places of its Jacobian")
    var max_step = f[unsafe_offset=_F_MAX]
    if not (max_step > Float64(0)):
        raise Error("ValueError: `max_step` must be positive.")
    ask.max_step = onumber(oword[W](max_step))
    var tol = List[Scalar[W]](capacity=n)
    stepper_tolerance(a[unsafe_offset=_A_RTOL], q[unsafe_offset=_I_RTOL], q[unsafe_offset=_I_RTOL_COUNT], f[unsafe_offset=_F_RTOL], n,
                      "ValueError: " + where + ": rtol must be a number or hold one for each of the " + String(n) + " components of y0", tol)
    stepper_rtol_floor(tol, n, ask.notices)
    stepper_one_rtol(tol, n, String("BDF") if method == STIFF_BDF else (String("Radau") if method == STIFF_RADAU else String("ARK324L2SA")), where)
    ask.rtol = onumber(tol[0])
    var absolute = List[Scalar[W]](capacity=n)
    stepper_tolerance(a[unsafe_offset=_A_ATOL], q[unsafe_offset=_I_ATOL], q[unsafe_offset=_I_ATOL_COUNT], f[unsafe_offset=_F_ATOL], n,
                      "ValueError: `atol` has wrong shape.", absolute)
    ask.atol = _numbers(absolute)
    for i in range(n):  # admission: atol
        if not (ask.atol[i] >= 0.0):
            raise Error("ValueError: `atol` must be positive.")
    ask.first_step = onumber(stepper_first_step(q[unsafe_offset=_I_FIRST_GIVEN] != 0, f[unsafe_offset=_F_FIRST], clock))
    if f[unsafe_offset=_F_LBAND] != -1.0 or f[unsafe_offset=_F_LBAND + 1] != -1.0 or f[unsafe_offset=_F_LBAND + 2] != -1.0:
        if not grad and slopes == 0:
            ask.notices.append("The following arguments have no effect for a chosen solver: `lband`, `uband`, `min_step`.")
    # the matrices
    ask.linear = _matrix(a, q, _A_LINEAR, 58, 62, n, String("linear"), where, q[unsafe_offset=_I_LINEAR_RANK])
    ask.mass = _matrix(a, q, _A_MASS, 60, 63, n, String("mass"), where, q[unsafe_offset=_I_MASS_RANK])
    ask.given = _matrix(a, q, _A_GIVEN, 61, 64, n, String("M"), where)
    ask.structure = _matrix(a, q, _A_SPARSITY, _I_SPARSITY_DTYPE, _I_SPARSITY_ROWS, n, String("jac_sparsity"), where)
    var solver = Int(f[unsafe_offset=_F_SOLVER])
    ask.solver = SOLVE_AUTO if solver == 0 else solver - 1
    ask.pre = Int(f[unsafe_offset=_F_PRE])
    if ask.given.given():
        if ask.pre != STIFF_PRE_NONE:
            raise Error("ValueError: " + where + ": M is a preconditioner, and so is preconditioner: give one of them")
        if not ask.given.acting():
            raise Error("ValueError: " + where + ": M must be a LinearOperator; sparse.linalg.aslinearoperator makes one of a matrix")
        ask.pre = STIFF_PRE_GIVEN
    if ask.solver == SOLVE_SPARSE and ask.pre != STIFF_PRE_NONE:
        raise Error("ValueError: " + where + ": linear_solver='sparse' factors the matrix itself and takes no preconditioner")
    if ask.solver == SOLVE_CG and (method == STIFF_RADAU or exponential):
        raise Error("ValueError: " + where + ": linear_solver='cg' needs a symmetric positive definite system, and this method solves a complex one: use "
                    + "'BDF' or 'ARK324L2SA', or linear_solver='gmres'")
    var contour = f[unsafe_offset=_F_CONTOUR]
    if contour != 0.0:
        if not exponential:
            raise Error("ValueError: " + where + ": contour_points is of 'ExponentialEuler' and 'ETDRK4' alone")
        # (1.0469 N is the contour's whole exponent: stiff/steps_etd.mojo `contour_reach`)
        if not (contour >= 4.0 and contour <= 32.0) or Float64(Int(contour)) != contour or Int(contour) % 2 != 0:
            raise Error("ValueError: " + where + ": contour_points must be an even whole number from 4 to 32")
        ask.contour = Int(contour)
    elif exponential and ask.wide:
        ask.contour = 32  # (float32's own 16 reach 5e-8)
    if ask.contour != 0 and Float64(pk_log(Float32(10.0 / ask.rtol))) >= 1.0469 * Float64(ask.contour):
        raise Error("ValueError: " + where + ": a contour of " + String(ask.contour) + " points does not reach rtol: its error falls as "
                    + "2.85 ** -contour_points, which must be under a tenth of rtol; give " + ("a larger rtol" if ask.contour == 32 else "more points"))
    # the programs
    var nargs = f5_count(opt_shape(q, 3)) if a[unsafe_offset=3] != 0 else 0
    ask.nargs = nargs
    if nargs > 0:
        ask.args = a[unsafe_offset=3]
        ask.args_there = on_device(q[unsafe_offset=I_DTYPE + 3])
    var fun = q[unsafe_offset=_I_FUN]
    var implicit = q[unsafe_offset=_I_IMPLICIT]
    if exponential and (not ask.linear.given() or implicit != 0):
        raise Error("ValueError: " + where + ": an exponential method takes linear, the part of dy/dt it solves exactly, and fun, the rest; it has no "
                    + "fun_implicit")
    if method == STIFF_ARK and not ask.linear.given() and implicit == 0:
        raise Error("ValueError: " + where + ": method='ARK324L2SA' takes fun explicitly: give the stiff part as linear or fun_implicit")
    if fun == 0 and implicit == 0 and not ask.linear.given():
        raise Error("TypeError: " + where + ": no function: give fun, a mojolearn.optimize.UserObjective over a saved mojolearn.ops program of t and y "
                    + "that answers dy/dt, or linear")
    # of a method that treats the parts apart fun is g and fun_implicit f (core/stiff_ask.mojo); of the others both are the one right side
    var apart = method == STIFF_ARK or exponential
    var f_handle = implicit if apart else fun
    var g_handle = fun if apart else implicit
    var f_name = String("fun_implicit") if apart else String("fun")
    var g_name = String("fun") if apart else String("fun_implicit")
    if f_handle != 0:
        ask.fun = _plan(f_handle, f_name, n, nargs, where, ask.wide, ask.fun_wide)
    if g_handle != 0:
        ask.beside = _plan(g_handle, g_name, n, nargs, where, ask.wide, ask.beside_wide)
    if grad:
        if f_handle != 0:
            ask.pull = um_pull_plan(opt_objective_record(f_handle, where, stepper_wrong(f_name)), n)
        if g_handle != 0:
            ask.pull_beside = um_pull_plan(opt_objective_record(g_handle, where, stepper_wrong(g_name)), n)
    return ask^


def _noted(mut ask: StiffAsk, result: Int) raises:
    """The answer's fields with the call's notices, minted."""
    var fields = List[ResultArray]()
    swap(fields, ask.fields)
    if len(ask.notices) > 0:
        result_notices_append(fields, ask.notices, List[Int](length=len(ask.notices), fill=MEMBER_NOTICE_CATEGORY_USER))
    f5_mint(fields^, result)


def stiff_ivp_run(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """integrate.solve_ivp's call as a spread integration, in float32 or, with dtype='float64', in float64."""
    if q[unsafe_offset=_I_WORD] == STEPPER_FLOAT64:
        _ivp_run[DType.uint64](a, q, f, String("mojolearn.integrate.solve_ivp"), False, False, 0, result)
    else:
        _ivp_run[DType.float32](a, q, f, String("mojolearn.integrate.solve_ivp"), False, False, 0, result)


def _ivp_run[W: DType](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, where: String, of_y0: Bool, of_args: Bool, columns: Int, result: Int) raises:
    """W, the integration's word: y0 and args, float32 or float64 (lane S10), are turned into it once where they lie (optimize/ivp_lent.mojo
    `StepperGiven`), themselves where they came in it. `columns` derivatives of each state beside it (0: none), in y0 and in args as said."""
    var y0 = StepperGiven[W](a[unsafe_offset=0], f5_count(opt_shape(q, 0)) if a[unsafe_offset=0] != 0 else 0, q[unsafe_offset=I_DTYPE])
    var args = StepperGiven[W](a[unsafe_offset=3], f5_count(opt_shape(q, 3)) if a[unsafe_offset=3] != 0 else 0, q[unsafe_offset=I_DTYPE + 3])
    var addresses = List[Int](capacity=_ADDRESSES)
    for k in range(_ADDRESSES):  # small-loop(the request's addresses)
        addresses.append(a[unsafe_offset=k])
    addresses[0] = y0.address
    addresses[3] = args.address
    var ask = _asked[W](f5_ints(Int(addresses.unsafe_ptr())), q, f, where, False, columns)
    _ = len(addresses)  # (read through its address above)
    ask.of_y0 = of_y0
    ask.of_args = of_args
    seam_stiff(ask)
    _ = y0^  # (read through their addresses by the integration)
    _ = args^
    _noted(ask, result)


def stiff_vjp_run(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """integrate.solve_ivp_vjp (stiff/adjoint.mojo)."""
    var where = String("mojolearn.integrate.solve_ivp_vjp")
    if a[unsafe_offset=_A_GRAD] == 0:
        raise Error("TypeError: " + where + ": grad_y is required")
    var wrt = q[unsafe_offset=_I_WRT]
    var slopes = 0
    var of_y0 = wrt != 2
    var of_args = wrt != 1 and a[unsafe_offset=3] != 0
    if a[unsafe_offset=_A_GRAD_SLOPES] != 0:  # (the numbers dy is in, as forward_sensitivity counts them)
        var states = opt_shape(q, 0) if a[unsafe_offset=0] != 0 else List[Int]()
        slopes = ((states[len(states) - 1] if of_y0 and len(states) > 0 else 0) + (f5_count(opt_shape(q, 3)) if of_args else 0))
        if slopes < 1:
            raise Error("ValueError: " + where + ": grad_dy is the gradient in forward_sensitivity's dy, and wrt is 'args', of which the call has none")
    elif wrt != 0:
        raise Error("ValueError: " + where + ": wrt says which numbers the dy of grad_dy is in, and no grad_dy is given")
    var ask = _asked(a, q, f, where, True, slopes)
    ask.of_y0 = of_y0
    ask.of_args = of_args
    var given = opt_shape(q, 4)
    var wanted = List[Int]()
    if ask.is_batch:
        wanted.append(ask.points)
    wanted.append(ask.n)
    wanted.append(len(ask.times) if ask.t_eval != 0 else (given[len(given) - 1] if len(given) > 0 else 0))
    if not _same_shape(given, wanted):
        raise Error("ValueError: " + where + ": grad_y has the shape of solve_ivp's y, " + f5_shape_text(wanted) + ", got " + f5_shape_text(given))
    ask.cotangent = a[unsafe_offset=_A_GRAD]
    ask.cotangent_there = on_device(q[unsafe_offset=_I_GRAD_DTYPE])
    ask.columns = wanted[len(wanted) - 1]
    if slopes > 0:
        wanted.insert(len(wanted) - 1, slopes)
        var beside = opt_shape(q, 5)
        if not _same_shape(beside, wanted):
            raise Error("ValueError: " + where + ": grad_dy has the shape of forward_sensitivity's dy, " + f5_shape_text(wanted) + ", got "
                        + f5_shape_text(beside))
        ask.slope_cotangent = a[unsafe_offset=_A_GRAD_SLOPES]
        ask.slope_cotangent_there = on_device(q[unsafe_offset=_I_GRAD_SLOPES_DTYPE])
    if q[unsafe_offset=_I_STORED] != 0:
        ask.stored = True
        if ask.linear.acting() or ask.mass.acting():
            raise Error("ValueError: " + where + ": matrix_gradients is of the numbers that linear and mass store: give them as matrices, not as "
                        + "LinearOperators")
    seam_stiff(ask)
    _noted(ask, result)


def _same_shape(given: List[Int], wanted: List[Int]) -> Bool:
    if len(given) != len(wanted):
        return False
    for k in range(len(wanted)):  # small-loop(a shape)
        if given[k] != wanted[k]:
            return False
    return True


def stiff_slopes_run[W: DType](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, of_y0: Bool, of_args: Bool, columns: Int, result: Int) raises:
    """integrate.forward_sensitivity's call in the word W, `columns` derivatives, as a spread integration of each state and its derivatives."""
    var where = String("mojolearn.integrate.forward_sensitivity")
    if q[unsafe_offset=_I_EVENTS] != 0:
        raise Error("ValueError: " + where + ": events are answered by the dense steps alone: give neither linear, jac_sparsity, linear_solver nor "
                    + "preconditioner")
    _ivp_run[W](a, q, f, where, of_y0, of_args, columns, result)
