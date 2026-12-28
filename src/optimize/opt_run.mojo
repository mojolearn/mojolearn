# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""RUN of the optimize door's results (lane typed-core-L2, 2026-12-04; docs/plans/TYPED_CORE.md): every decision the
door's PACK made on the kernels' info words, on typed values only.

    opt_qp_info / opt_qp_info_row      an osqp info row: the float32 words read as the status code, iteration count
                                       and float64 residuals (one problem), or written into the batch's typed
                                       columns (row t of B), returning the row's status code
    opt_qp_status_text                 osqp's status string of a code
    opt_lp_info / opt_lp_info_row      a linprog info row (binary64 words for the simplex method, float32 for PDLP)
    opt_lp_success / opt_lp_message    scipy's success flag and message of a code
    opt_min_info / opt_min_info_row    a minimize info row: the kernel code and scipy's status for the method
    opt_min_status / opt_min_message   scipy's status (L-BFGS-B, Nelder-Mead, SLSQP) and message of a code

The door (bindings/optimize_door.mojo) wraps what these return into Python objects and decides nothing. Every
expression is the one the door's PACK had (`Int(f32)`, `Float64(f32)`, `Int32(code)`), so no value changes.
No Python object, no module state.
"""
from optimize.words import (
    QI_STATUS, QI_ITER, QI_OBJ, QI_PRI, QI_DUA, QI_RHO, QI_POLISH, QI_LEN,
    QP_SOLVED, QP_MAX_ITER, QP_PRIMAL_INFEASIBLE, QP_DUAL_INFEASIBLE, QP_NON_CONVEX,
    LI_STATUS, LI_ITER, LI_FUN, LI_LEN, LP_SUCCESS, LP_ITERATION_LIMIT, LP_INFEASIBLE, LP_UNBOUNDED,
    MI_STATUS, MI_ITER, MI_NFEV, MI_FUN, MI_LEN, MIN_SUCCESS, MIN_MAXFEV, MIN_LINE_SEARCH, MIN_INFEASIBLE,
    MIN_NEWTON_CG, MIN_POWELL, MIN_TNC, MIN_TRUST_CONSTR, MM_SUCCESS, MM_MAXFEV, MM_MAXITER, MM_PRECISION, MM_NAN,
    MM_CURVATURE, MM_OUTSIDE, MM_NO_MODEL, MM_NOT_PSD, TC_GTOL, TC_XTOL, TC_VIOLATED, TNC_LOCAL, TNC_F, TNC_X, TNC_MAXFUN, TNC_SEARCH,
)
from optimize.words import (  # lane w747: the solver an LP's info row names
    LI_SOLVER, LP_SOLVER_PRIMAL_SIMPLEX, LP_SOLVER_DUAL_SIMPLEX, LP_SOLVER_IPM, LP_SOLVER_PDLP,
    LP_SOLVER_MILP, LI_RESTARTS, LI_DUA, LI_GAP,
)

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]


@always_inline
def _f32_at(addr: Int, i: Int) -> Float32:
    return _F32P(unsafe_from_address=addr)[unsafe_offset=i]


@always_inline
def _f64_at(addr: Int, i: Int) -> Float64:
    return _F64P(unsafe_from_address=addr)[unsafe_offset=i]


# ---------------------------------------------------------------- solve_qp


def opt_qp_status_text(code: Int) -> String:
    """osqp's status strings."""
    if code == QP_SOLVED:
        return "solved"
    if code == QP_MAX_ITER:
        return "maximum iterations reached"
    if code == QP_PRIMAL_INFEASIBLE:
        return "primal infeasible"
    if code == QP_DUAL_INFEASIBLE:
        return "dual infeasible"
    if code == QP_NON_CONVEX:
        return "problem non convex"
    return "unsolved"


@fieldwise_init
struct OptQpInfo(ImplicitlyCopyable, Movable):
    """One problem's osqp info: status code, iterations and the float64 values of the float32 words."""
    var code: Int
    var iter: Int
    var obj: Float64
    var pri: Float64
    var dua: Float64
    var rho: Float64


def opt_qp_info(info: Int) -> OptQpInfo:
    """The info of a single (unbatched) problem."""
    return OptQpInfo(Int(_f32_at(info, QI_STATUS)), Int(_f32_at(info, QI_ITER)), Float64(_f32_at(info, QI_OBJ)),
                     Float64(_f32_at(info, QI_PRI)), Float64(_f32_at(info, QI_DUA)), Float64(_f32_at(info, QI_RHO)))


@always_inline
def opt_qp_info_row(info: Int, t: Int, codes: Int, iters: Int, objs: Int, pris: Int, duas: Int, rhos: Int,
                    polished: Int) -> Int:
    """Row `t` of a batch into the typed columns (int32 codes, iterations and status_polish, float32 values); its status
    code."""
    var row = t * QI_LEN
    _I32P(unsafe_from_address=polished)[unsafe_offset=t] = Int32(Int(_f32_at(info, row + QI_POLISH)))
    var code = Int(_f32_at(info, row + QI_STATUS))
    _I32P(unsafe_from_address=codes)[unsafe_offset=t] = Int32(code)
    _I32P(unsafe_from_address=iters)[unsafe_offset=t] = Int32(Int(_f32_at(info, row + QI_ITER)))
    _F32P(unsafe_from_address=objs)[unsafe_offset=t] = _f32_at(info, row + QI_OBJ)
    _F32P(unsafe_from_address=pris)[unsafe_offset=t] = _f32_at(info, row + QI_PRI)
    _F32P(unsafe_from_address=duas)[unsafe_offset=t] = _f32_at(info, row + QI_DUA)
    _F32P(unsafe_from_address=rhos)[unsafe_offset=t] = _f32_at(info, row + QI_RHO)
    return code


# ---------------------------------------------------------------- linprog


@always_inline
def opt_lp_success(code: Int) -> Bool:
    return code == LP_SUCCESS


def opt_lp_solver_name(solver: Int) -> String:
    """The solver an info row names (lane w747: LI_SOLVER, written by the body that ran)."""
    if solver == LP_SOLVER_PRIMAL_SIMPLEX:
        return "primal simplex"
    if solver == LP_SOLVER_DUAL_SIMPLEX:
        return "dual simplex"
    if solver == LP_SOLVER_IPM:
        return "interior point"
    if solver == LP_SOLVER_PDLP:
        return "PDLP"
    if solver == LP_SOLVER_MILP:
        return "branch and bound over the dual simplex"
    return "unknown solver"


def opt_lp_message(code: Int, solver: Int) -> String:
    """scipy.optimize.linprog's messages, in its words, then the solver that ran in brackets (lane w747; scipy's
    HiGHS methods end their message with HiGHS's own status the same way), so the answer says which body a method
    word reached."""
    var text = String("Numerical difficulties were encountered.")
    if code == LP_SUCCESS:
        text = String("Optimization terminated successfully.")
    elif code == LP_ITERATION_LIMIT:
        text = String("The iteration limit was reached before the algorithm converged.")
    elif code == LP_INFEASIBLE:
        text = String("The algorithm terminated successfully and determined that the problem is infeasible.")
    elif code == LP_UNBOUNDED:
        text = String("The algorithm terminated successfully and determined that the problem is unbounded.")
    return text + " (" + opt_lp_solver_name(solver) + ")"


@always_inline
def opt_lp_mip_row(info: Int, t: Int, ran: Bool, counts: Int, bounds: Int, gaps: Int):
    """Row `t`'s scipy mip_node_count, mip_dual_bound and mip_gap into the typed columns (int32, float64, float64):
    the integer programs' info words (LI_RESTARTS, LI_DUA, LI_GAP of a binary64 row) when the search `ran`, else
    scipy's values for an integrality that names no integer variable: 0, 0.0 and 0.0."""
    var row = t * LI_LEN
    if ran:
        _I32P(unsafe_from_address=counts)[unsafe_offset=t] = Int32(Int(_f64_at(info, row + LI_RESTARTS)))
        _F64P(unsafe_from_address=bounds)[unsafe_offset=t] = _f64_at(info, row + LI_DUA)
        _F64P(unsafe_from_address=gaps)[unsafe_offset=t] = _f64_at(info, row + LI_GAP)
    else:
        _I32P(unsafe_from_address=counts)[unsafe_offset=t] = Int32(0)
        _F64P(unsafe_from_address=bounds)[unsafe_offset=t] = Float64(0)
        _F64P(unsafe_from_address=gaps)[unsafe_offset=t] = Float64(0)


@always_inline
def opt_lp_solver_row(info: Int, t: Int, simplex: Bool) -> Int:
    """The solver word of row `t` (binary64 words for the float64 methods, float32 for PDLP)."""
    var at = t * LI_LEN + LI_SOLVER
    return Int(_f64_at(info, at)) if simplex else Int(_f32_at(info, at))


@fieldwise_init
struct OptLpInfo(ImplicitlyCopyable, Movable):
    var code: Int
    var nit: Int
    var fun: Float64


def opt_lp_info(info: Int, simplex: Bool) -> OptLpInfo:
    """The info of a single problem: binary64 words for the simplex method, float32 words for PDLP."""
    var code = Int(_f64_at(info, LI_STATUS)) if simplex else Int(_f32_at(info, LI_STATUS))
    var nit = Int(_f64_at(info, LI_ITER)) if simplex else Int(_f32_at(info, LI_ITER))
    var fun = _f64_at(info, LI_FUN) if simplex else Float64(_f32_at(info, LI_FUN))
    return OptLpInfo(code, nit, fun)


@always_inline
def opt_lp_info_row(info: Int, t: Int, simplex: Bool, funs: Int, codes: Int, nits: Int) -> Int:
    """Row `t` of a batch into the typed columns (`funs` float64 for the simplex method, float32 for PDLP); its
    status code."""
    var row = t * LI_LEN
    var code = 0
    if simplex:
        code = Int(_f64_at(info, row + LI_STATUS))
        _I32P(unsafe_from_address=nits)[unsafe_offset=t] = Int32(Int(_f64_at(info, row + LI_ITER)))
        _F64P(unsafe_from_address=funs)[unsafe_offset=t] = _f64_at(info, row + LI_FUN)
    else:
        code = Int(_f32_at(info, row + LI_STATUS))
        _I32P(unsafe_from_address=nits)[unsafe_offset=t] = Int32(Int(_f32_at(info, row + LI_ITER)))
        _F32P(unsafe_from_address=funs)[unsafe_offset=t] = _f32_at(info, row + LI_FUN)
    _I32P(unsafe_from_address=codes)[unsafe_offset=t] = Int32(code)
    return code


# ---------------------------------------------------------------- minimize


def _min_message(code: Int, lbfgs: Bool) -> String:
    if code == MIN_SUCCESS:
        return "Optimization terminated successfully."
    if code == MIN_LINE_SEARCH:
        return "ABNORMAL_TERMINATION_IN_LNSRCH"
    if code == MIN_MAXFEV:
        # lane w641 (T1): L-BFGS-B's maxfun stop in SciPy's words (scipy/optimize/_lbfgsb_py.py: status 1)
        if lbfgs:
            return "STOP: TOTAL NO. OF F,G EVALUATIONS EXCEEDS LIMIT"
        return "Maximum number of function evaluations has been exceeded."
    if lbfgs:
        return "STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT"
    return "Maximum number of iterations has been exceeded."


def _sqp_status(code: Int) -> Int:
    """lane nf-leftovers-2: scipy's SLSQP status words: 0 success, 4 constraints incompatible (here: violated at the
    stop), 8 a non-descent direction for the line search, 9 the iteration limit."""
    if code == MIN_SUCCESS:
        return 0
    if code == MIN_INFEASIBLE:
        return 4
    if code == MIN_LINE_SEARCH:
        return 8
    return 9


def _sqp_message(code: Int) -> String:
    if code == MIN_SUCCESS:
        return "Optimization terminated successfully"
    if code == MIN_INFEASIBLE:
        return "Inequality constraints incompatible"
    if code == MIN_LINE_SEARCH:
        return "Positive directional derivative for linesearch"
    return "Iteration limit reached"


def _min_status(code: Int, lbfgs: Bool) -> Int:
    """scipy's status: 0 success; L-BFGS-B 1 for its iteration limit and 2 for an abnormal line search;
    Nelder-Mead 1 for its evaluation limit and 2 for its iteration limit."""
    if code == MIN_SUCCESS:
        return 0
    if lbfgs:
        return 2 if code == MIN_LINE_SEARCH else 1
    return 1 if code == MIN_MAXFEV else 2


@always_inline
def opt_min_status(code: Int, lbfgs: Bool, slsqp: Bool) -> Int:
    """scipy's status of the method's kernel code."""
    return _sqp_status(code) if slsqp else _min_status(code, lbfgs)


@always_inline
def opt_min_message(code: Int, lbfgs: Bool, slsqp: Bool) -> String:
    return _sqp_message(code) if slsqp else _min_message(code, lbfgs)


# lane w730: BFGS, CG, Newton-CG, Powell and TNC (optimize/min_methods_body.mojo's MM_* and TNC_* words)


def opt_method_status(method: Int, code: Int) -> Int:
    """scipy's status of the method's kernel code (scipy/optimize/_optimize.py: BFGS and CG 1 maxiter, 2 precision
    loss, 3 NaN; Newton-CG the same, 3 also for a Hessian that is not positive definite; Powell 1 maxfev, 2 maxiter,
    3 NaN, 4 outside the bounds; _trustregion.py: 1 maxiter, 2 no predicted improvement, 3 no Cholesky factor, and
    here 3 for a NaN too). TNC's and trust-constr's codes are scipy's own."""
    if method == MIN_TNC or method == MIN_TRUST_CONSTR:
        return code
    if code == MM_SUCCESS:
        return 0
    if code == MM_NO_MODEL:
        return 2
    if code == MM_NAN or code == MM_CURVATURE or code == MM_NOT_PSD:
        return 3
    if code == MM_OUTSIDE:
        return 4
    if code == MM_MAXITER:
        return 2 if method == MIN_POWELL else 1
    return 2 if code == MM_PRECISION else 1  # else MM_MAXFEV


def opt_method_success(method: Int, code: Int) -> Bool:
    """scipy's success: status 0; TNC's -1 < rc < 3; trust-constr's 1 and 2."""
    if method == MIN_TRUST_CONSTR:
        return code == TC_GTOL or code == TC_XTOL
    return code < 3 if method == MIN_TNC else code == MM_SUCCESS


def _tnc_message(code: Int) -> String:
    """scipy/optimize/_tnc.py RCSTRINGS."""
    if code == TNC_LOCAL:
        return "Local minimum reached (|pg| ~= 0)"
    if code == TNC_F:
        return "Converged (|f_n-f_(n-1)| ~= 0)"
    if code == TNC_X:
        return "Converged (|x_n-x_(n-1)| ~= 0)"
    if code == TNC_MAXFUN:
        return "Max. number of function evaluations reached"
    if code == TNC_SEARCH:
        return "Linear search failed"
    return "Unable to progress"


def _trust_constr_message(code: Int) -> String:
    """scipy/optimize/_trustregion_constr/minimize_trustregion_constr.py TERMINATION_MESSAGES."""
    if code == TC_GTOL:
        return "`gtol` termination condition is satisfied."
    if code == TC_XTOL:
        return "`xtol` termination condition is satisfied."
    if code == TC_VIOLATED:
        return "Constraint violation exceeds 'gtol'"
    return "The maximum number of function evaluations is exceeded."


def opt_method_message(method: Int, code: Int) -> String:
    """scipy's message of the method's kernel code (_optimize.py `_status_message`; Newton-CG's begin with
    "Warning: ")."""
    if method == MIN_TNC:
        return _tnc_message(code)
    if method == MIN_TRUST_CONSTR:
        return _trust_constr_message(code)
    if code == MM_SUCCESS:
        return "Optimization terminated successfully."
    if code == MM_NO_MODEL:
        return "A bad approximation caused failure to predict improvement."
    if code == MM_NOT_PSD:
        return "A linalg error occurred, such as a non-psd Hessian."
    if code == MM_NAN:
        return "NaN result encountered."
    if code == MM_OUTSIDE:
        return "The result is outside of the provided bounds."
    var text = String("Maximum number of iterations has been exceeded.")
    if code == MM_MAXFEV:
        text = String("Maximum number of function evaluations has been exceeded.")
    elif code == MM_PRECISION:
        text = String("Desired error not necessarily achieved due to precision loss.")
    elif code == MM_CURVATURE:
        text = String("CG iterations didn't converge. The Hessian is not positive definite.")
    return ("Warning: " + text) if method == MIN_NEWTON_CG else text


@fieldwise_init
struct OptMinInfo(ImplicitlyCopyable, Movable):
    """One problem's kernel code, scipy's status of it and its success (status 0), its counts and value."""
    var code: Int
    var status: Int
    var success: Bool
    var fun: Float64
    var nit: Int
    var nfev: Int


def opt_min_info(info: Int, lbfgs: Bool, slsqp: Bool) -> OptMinInfo:
    """The info of a single problem."""
    var code = Int(_f32_at(info, MI_STATUS))
    var st = opt_min_status(code, lbfgs, slsqp)
    return OptMinInfo(code, st, st == 0, Float64(_f32_at(info, MI_FUN)), Int(_f32_at(info, MI_ITER)),
                      Int(_f32_at(info, MI_NFEV)))


@fieldwise_init
struct OptMinRow(ImplicitlyCopyable, Movable):
    var code: Int
    var success: Bool


@always_inline
def opt_min_info_row(info: Int, t: Int, lbfgs: Bool, slsqp: Bool, funs: Int, codes: Int, nits: Int,
                     nfevs: Int) -> OptMinRow:
    """Row `t` of a batch into the typed columns (float32 values, int32 status, iterations and evaluations)."""
    var row = t * MI_LEN
    var code = Int(_f32_at(info, row + MI_STATUS))
    var st = opt_min_status(code, lbfgs, slsqp)
    _F32P(unsafe_from_address=funs)[unsafe_offset=t] = _f32_at(info, row + MI_FUN)
    _I32P(unsafe_from_address=codes)[unsafe_offset=t] = Int32(st)
    _I32P(unsafe_from_address=nits)[unsafe_offset=t] = Int32(Int(_f32_at(info, row + MI_ITER)))
    _I32P(unsafe_from_address=nfevs)[unsafe_offset=t] = Int32(Int(_f32_at(info, row + MI_NFEV)))
    return OptMinRow(code, st == 0)
