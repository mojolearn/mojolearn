# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CALLS OF A SPREAD INTEGRATION (lane S11, 2027-01-01): integrate.solve_ivp with a linear part, a sparse or matrix-free linear solver, a
sparse mass or a method that treats the parts of the equation apart; integrate.solve_ivp_vjp, its gradient; and
integrate.forward_sensitivity with one of those. This file reads and admits the request, lowers the programs and lays out the StiffAsk
(stiff/ask.mojo) that the stiff unit answers (stiff/seam_stiff.mojo); no step is compiled here.

THE REQUEST is solve_ivp's (optimize/ivp_fn_entry.mojo), and in its free words:
  addresses 12 linear, 13 mass, 14 M
  ints  57, 58, 60, 61  the dtype words of jac_sparsity, linear, mass and M (uint32: a linear operator's words)
        62, 63, 64  the rows of linear, mass and M (an operator's: its words); 65, 66, 69 their ranks; 68 the columns of every matrix
        70  the handle of fun_implicit (0: none)
  floats 8 linear_solver (0 None, then SOLVE_* + 1), 9 preconditioner (0 None, 1 'jacobi', 2 'ilu')
of solve_ivp_vjp also address 4 grad_y, its rank in int 4, its extents from int 40 and its dtype word in int 73.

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
from core.fn_f5_shared import F5FloatPtr, F5IntPtr, f5_count, f5_floats, f5_mint, f5_shape_text
from core.member_dtypes import MEMBER_U32
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_USER
from core.result_array import result_notices_append
from core.result_store import ResultArray
from core.sparse_admit import SPARSE_LAYOUT_BIT
from core.sparse_coo_csr_impl import sparse_dense_row_counts
from optimize.asked_programs import GivenProgram
from optimize.fn_shared import opt_objective_record, opt_shape
from optimize.lent_parts import I_DTYPE
from optimize.stepper_answer import stepper_finite, stepper_first_step, stepper_one_rtol, stepper_rtol_floor, stepper_span
from optimize.stepper_call import stepper_checked, stepper_times, stepper_tolerance, stepper_wrong
from optimize.words import IVJ_EXACT
from pkpd.codes import PK_METHOD_BDF, PK_METHOD_RADAU
from stiff.ask import (
    SOLVE_AUTO, SOLVE_CG, SOLVE_SPARSE, STIFF_ARK, STIFF_BDF, STIFF_ETDRK4, STIFF_EULER, STIFF_PRE_GIVEN, STIFF_PRE_NONE, STIFF_RADAU,
    StiffAsk, StiffMatrix,
)
from stiff.seam_stiff import seam_stiff
from usermodel.lower import um_plan_header, um_pull_plan
from usermodel.words import UH_OUTN

comptime OPTIMIZE_FN_SOLVE_IVP_VJP = 35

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
comptime _I_FUN = 72
comptime _I_EVENTS = 73
comptime _I_GRAD_DTYPE = 73
comptime _I_JAC_FORM = 75
comptime _I_FIRST_GIVEN = 76
comptime _I_RTOL = 77
comptime _I_ATOL = 78
comptime _I_METHOD = 79
comptime _I_RTOL_COUNT = 80
comptime _I_ATOL_COUNT = 81
comptime _I_KEPT = 84
comptime _I_DENSE = 85
comptime _I_IMPLICIT = 70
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

#: module note OWED A/B
comptime STIFF_SPREAD_DENSE_STRUCTURE = is_defined["MOJOLEARN_STIFF_FAST_SPREAD_DENSE_STRUCTURE"]()
comptime _SPREAD_OPERATIONS = 600000
comptime _SPARSE_PART = 16


def _dense_costs_more(n: Int) -> Bool:
    """The module note's count of a Newton iteration, in operations of one thread."""
    return n * n + 2 * n * n * n // 9 > _SPREAD_OPERATIONS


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
            or q[unsafe_offset=_I_METHOD] >= IVP_METHOD_ARK)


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


def _matrix(a: F5IntPtr, q: F5IntPtr, address: Int, dtype_at: Int, rows_at: Int, n: Int, name: String, where: String) raises -> StiffMatrix:
    """One of the call's (n, n) arguments."""
    if a[unsafe_offset=address] == 0:
        return StiffMatrix()
    var dtype = q[unsafe_offset=dtype_at]
    var rows = q[unsafe_offset=rows_at]
    if dtype == MEMBER_U32:
        return StiffMatrix(a[unsafe_offset=address], dtype, rows)
    if rows != n or q[unsafe_offset=_I_COLUMNS] != n:
        raise Error("ValueError: " + where + ": " + name + " must have shape (" + String(n) + ", " + String(n) + "), a row and a column a component of y0, got ("
                    + String(rows) + ", " + String(q[unsafe_offset=_I_COLUMNS]) + ")")
    return StiffMatrix(a[unsafe_offset=address], dtype, 0)


def _plan(handle: Int, name: String, n: Int, nargs: Int, where: String) raises -> List[Float32]:
    """A program of the call, its inputs and its answer checked."""
    var given = GivenProgram(handle)
    if given.asks():
        raise Error("ValueError: " + where + ": the program of " + name + " calls functions of the library: one large state is integrated by programs of "
                    + "elementwise operations, sums and matrix products")
    var plan = stepper_checked(given.take(where, stepper_wrong(name)), name, n, nargs, where, False)
    if um_plan_header(plan, UH_OUTN) != n:
        raise Error("ValueError: " + where + ": the program of " + name + " answers " + String(um_plan_header(plan, UH_OUTN)) + " values; dy/dt has the "
                    + String(n) + " of y0")
    return plan^


def _asked(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, where: String, grad: Bool, slopes: Int) raises -> StiffAsk:
    """The request read, in solve_ivp's order of refusals, then the programs."""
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
        raise Error("ValueError: " + where + ": linear, mass, M, fun_implicit, linear_solver and preconditioner belong to an implicit step: "
                    + ("method='BDF' has it here" if slopes > 0 else "use method='BDF', 'Radau', 'ARK324L2SA', 'ExponentialEuler' or 'ETDRK4'"))
    var exponential = method == STIFF_EULER or method == STIFF_ETDRK4
    var clock = stepper_span(a[unsafe_offset=1], opt_shape(q, 1), where)
    var shape = opt_shape(q, 0)
    if len(shape) != 1 and (len(shape) != 2 or slopes > 0):
        raise Error("ValueError: `y0` must be 1-dimensional.")
    var n = shape[len(shape) - 1]
    var B = shape[0] if len(shape) == 2 else 1
    if B < 1 or n < 1:
        raise Error("ValueError: " + where + ": y0 is empty")
    var ask = StiffAsk(method, n, 1 + slopes if slopes > 0 else B)
    ask.slopes = slopes
    ask.is_batch = len(shape) == 2
    ask.t0 = clock.t0
    ask.tf = clock.tf
    ask.y0 = a[unsafe_offset=0]
    ask.y0_there = on_device(q[unsafe_offset=I_DTYPE])
    if a[unsafe_offset=2] != 0:
        ask.times = stepper_times(f5_floats(a[unsafe_offset=2]), opt_shape(q, 2), clock.t0, clock.tf)
        ask.t_eval = a[unsafe_offset=2]
    if not stepper_finite(ask.y0, B * n, ask.y0_there):
        raise Error("ValueError: All components of the initial state `y0` must be finite.")
    if not grad and slopes == 0:
        if q[unsafe_offset=_I_EVENTS] != 0 or q[unsafe_offset=_I_DENSE] != 0:
            raise Error("ValueError: " + where + ": events and dense_output are answered by the dense steps alone: give t_eval, and neither linear, mass, "
                        + "linear_solver nor a sparse jac_sparsity")
    if ask.is_batch and ask.t_eval == 0:
        raise Error("ValueError: " + where + ": a batch of large states takes one sequence of steps, answered at t_eval: give it")
    if q[unsafe_offset=_I_JAC_FORM] != IVJ_EXACT:
        raise Error("ValueError: " + where + ": jac is a dense matrix, which a sparse or matrix-free step does not make: the program of fun is "
                    + "differentiated exactly; give jac_sparsity for the places of its Jacobian")
    var max_step = f[unsafe_offset=_F_MAX]
    if not (max_step > Float64(0)):
        raise Error("ValueError: `max_step` must be positive.")
    ask.max_step = Float32(max_step)
    var tol = List[Float32](capacity=n)
    stepper_tolerance(a[unsafe_offset=_A_RTOL], q[unsafe_offset=_I_RTOL], q[unsafe_offset=_I_RTOL_COUNT], f[unsafe_offset=_F_RTOL], n,
                      "ValueError: " + where + ": rtol must be a number or hold one for each of the " + String(n) + " components of y0", tol)
    stepper_rtol_floor(tol, n, ask.notices)
    stepper_one_rtol(tol, n, String("BDF") if method == STIFF_BDF else (String("Radau") if method == STIFF_RADAU else String("ARK324L2SA")), where)
    ask.rtol = tol[0]
    stepper_tolerance(a[unsafe_offset=_A_ATOL], q[unsafe_offset=_I_ATOL], q[unsafe_offset=_I_ATOL_COUNT], f[unsafe_offset=_F_ATOL], n,
                      "ValueError: `atol` has wrong shape.", ask.atol)
    for i in range(n):  # admission: atol
        if not (ask.atol[i] >= Float32(0)):
            raise Error("ValueError: `atol` must be positive.")
    ask.first_step = stepper_first_step(q[unsafe_offset=_I_FIRST_GIVEN] != 0, f[unsafe_offset=_F_FIRST], clock)
    if f[unsafe_offset=_F_LBAND] != -1.0 or f[unsafe_offset=_F_LBAND + 1] != -1.0 or f[unsafe_offset=_F_LBAND + 2] != -1.0:
        if not grad and slopes == 0:
            ask.notices.append("The following arguments have no effect for a chosen solver: `lband`, `uband`, `min_step`.")
    # the matrices
    ask.linear = _matrix(a, q, _A_LINEAR, 58, 62, n, String("linear"), where)
    ask.mass = _matrix(a, q, _A_MASS, 60, 63, n, String("mass"), where)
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
    # of a method that treats the parts apart fun is g and fun_implicit f (stiff/ask.mojo); of the others both are the one right side
    var apart = method == STIFF_ARK or exponential
    var f_handle = implicit if apart else fun
    var g_handle = fun if apart else implicit
    var f_name = String("fun_implicit") if apart else String("fun")
    var g_name = String("fun") if apart else String("fun_implicit")
    if f_handle != 0:
        ask.fun = _plan(f_handle, f_name, n, nargs, where)
    if g_handle != 0:
        ask.beside = _plan(g_handle, g_name, n, nargs, where)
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
    """integrate.solve_ivp's call as a spread integration."""
    var ask = _asked(a, q, f, String("mojolearn.integrate.solve_ivp"), False, 0)
    seam_stiff(ask)
    _noted(ask, result)


def stiff_vjp_run(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """integrate.solve_ivp_vjp (stiff/adjoint.mojo)."""
    var where = String("mojolearn.integrate.solve_ivp_vjp")
    if a[unsafe_offset=_A_GRAD] == 0:
        raise Error("TypeError: " + where + ": grad_y is required")
    var ask = _asked(a, q, f, where, True, 0)
    var given = opt_shape(q, 4)
    var wanted = List[Int]()
    if ask.is_batch:
        wanted.append(ask.B)
    wanted.append(ask.n)
    wanted.append(len(ask.times) if ask.t_eval != 0 else (given[len(given) - 1] if len(given) > 0 else 0))
    var same = len(given) == len(wanted)
    for k in range(len(wanted)):  # small-loop(a shape)
        same = same and given[k] == wanted[k]
    if not same:
        raise Error("ValueError: " + where + ": grad_y has the shape of solve_ivp's y, " + f5_shape_text(wanted) + ", got " + f5_shape_text(given))
    ask.cotangent = a[unsafe_offset=_A_GRAD]
    ask.cotangent_there = on_device(q[unsafe_offset=_I_GRAD_DTYPE])
    ask.columns = wanted[len(wanted) - 1]
    seam_stiff(ask)
    _noted(ask, result)


def stiff_slopes_run(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, of_y0: Bool, of_args: Bool, columns: Int, result: Int) raises:
    """integrate.forward_sensitivity's call, `columns` derivatives, as a spread integration of the state and each of them."""
    var where = String("mojolearn.integrate.forward_sensitivity")
    if q[unsafe_offset=_I_EVENTS] != 0:
        raise Error("ValueError: " + where + ": events are answered by the dense steps alone: give neither linear, jac_sparsity, linear_solver nor "
                    + "preconditioner")
    var ask = _asked(a, q, f, where, False, columns)
    ask.of_y0 = of_y0
    ask.of_args = of_args
    seam_stiff(ask)
    _noted(ask, result)
