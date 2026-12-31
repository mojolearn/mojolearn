# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE TYPED ENTRY OF scipy.optimize's ROOT FINDING, GLOBAL SEARCHES, OLDER NAMES AND TOOLS (lane w750, 2026-12-23): the
table "mojolearn.optimize.search.v1", one Python-free `NativeDescriptorCall` per column (`optimize_search_fn_v1[DEVICE]`:
DEVICE False the host column, True this library's GPU). core/schema/functions/optimize_root.json, optimize_global.json,
optimize_older.json and optimize_tools.json describe the public functions over the operations below; the request is
optimize/search_request.mojo's, and each operation's file states its own words:

    optimize/root_fn_entry.mojo     1 to 3
    optimize/tools_fn_entry.mojo    4 and 24 to 33
    optimize/global_fn_entry.mojo   5 to 7, 9 and 10
    optimize/shgo_fn_run.mojo       8
    optimize/legacy_fn_entry.mojo   11 to 23 and 34

The RESULT is minted by the operation. Once per call; no state."""
from core.device_write import on_device  # lane w1278
from core.fn_f5_shared import f5_count, f5_floats, f5_ints
from core.lent_wide import LentWide  # lane w1278: a float32 tensor lent to a quasi-Newton function
from core.native_descriptor_abi import NativeDescriptorError
from optimize.fn_shared import opt_shape  # lane w1278
from optimize.lent_parts import S_DTYPE  # lane w1278
from optimize.quasi_newton_entry import QUASI_LAST  # lane w1278
from core.native_descriptor_call import native_descriptor_report
from optimize.dense_fn_run import dense_run
from optimize.global_fn_entry import (
    annealing_run, basinhopping_run, brute_run, direct_run, evolution_run,
)
from optimize.shgo_fn_run import shgo_run
from optimize.legacy_fn_entry import (
    bracket_run, brent_run, fmin_bfgs_run, fmin_cg_run, fmin_cobyla_run, fmin_l_bfgs_b_run, fmin_ncg_run,
    fmin_powell_run, fmin_run, fmin_slsqp_run, fmin_tnc_run, fminbound_run, leastsq_run,
)
from optimize.root_fn_entry import fixed_point_run, fsolve_run, nonlin_run, root_run
from optimize.quasi_newton_entry import QUASI_FIRST, quasi_newton_run
from optimize.quasi_strategy import QUASI_NEW_FIRST, QUASI_NEW_LAST, quasi_strategy_run
from optimize.search_request import SEARCH_FN_ADDRESSES, SEARCH_FN_FLOATS, SEARCH_FN_INTS, SearchCall
from optimize.tools_body import ROSEN_HESSIAN, ROSEN_PRODUCT, ROSEN_SLOPE, ROSEN_VALUE
from optimize.tools_fn_entry import (
    approx_fprime_run, assignment_run, bounds_run, check_grad_run, line_search_run, linear_constraint_run,
    lsq_linear_run, rosen_run,
)

comptime OPTIMIZE_SEARCH_ABI = "mojolearn.optimize.search.v1"
comptime OPTIMIZE_SEARCH_OPERATION_COUNT = QUASI_NEW_LAST + 1
comptime OPTIMIZE_SEARCH_OPERATIONS = "1 root -;2 fsolve -;3 fixed_point -;4 lsq_linear -;5 differential_evolution -;6 dual_annealing -;7 basinhopping -;8 shgo -;9 direct -;10 brute -;11 fmin -;12 fmin_powell -;13 fmin_bfgs -;14 fmin_cg -;15 fmin_ncg -;16 fmin_l_bfgs_b -;17 fmin_tnc -;18 fmin_slsqp -;19 fminbound -;20 brent -;21 golden -;22 bracket -;23 leastsq -;24 line_search -;25 approx_fprime -;26 check_grad -;27 rosen -;28 rosen_der -;29 rosen_hess -;30 rosen_hess_prod -;31 quadratic_assignment -;32 Bounds -;33 LinearConstraint -;34 fmin_cobyla -;35 broyden1 -;36 broyden2 -;37 anderson -;38 newton_krylov -;39 linearmixing -;40 diagbroyden -;41 excitingmixing -;42 quasi_newton_start -;43 bfgs_update -;44 sr1_update -;45 quasi_newton_dot -;46 quasi_newton_matrix -;47 lbfgs_inverse_product -;48 lbfgs_inverse_dense -;49 ode_solution_evaluate -;50 bfgs_new -;51 sr1_new -"


def _name(operation: Int) -> String:
    """The public name a call's refusals start with."""
    var names: List[String] = [
        "", "root", "fsolve", "fixed_point", "lsq_linear", "differential_evolution", "dual_annealing", "basinhopping",
        "shgo", "direct", "brute", "fmin", "fmin_powell", "fmin_bfgs", "fmin_cg", "fmin_ncg", "fmin_l_bfgs_b",
        "fmin_tnc", "fmin_slsqp", "fminbound", "brent", "golden", "bracket", "leastsq", "line_search", "approx_fprime",
        "check_grad", "rosen", "rosen_der", "rosen_hess", "rosen_hess_prod", "quadratic_assignment", "Bounds",
        "LinearConstraint", "fmin_cobyla", "broyden1", "broyden2", "anderson", "newton_krylov", "linearmixing",
        "diagbroyden", "excitingmixing", "quasi_newton_start", "bfgs_update", "sr1_update", "quasi_newton_dot",
        "quasi_newton_matrix", "lbfgs_inverse_product", "lbfgs_inverse_dense", "ode_solution_evaluate",
        "BFGS", "SR1",
    ]
    return names[operation].copy()


def _run[DEVICE: Bool](operation: Int, call: SearchCall) raises:
    if operation == 1:
        root_run[DEVICE](call)
    elif operation == 2:
        fsolve_run[DEVICE](call)
    elif operation == 3:
        fixed_point_run[DEVICE](call)
    elif operation == 4:
        lsq_linear_run[DEVICE](call)
    elif operation == 5:
        evolution_run[DEVICE](call)
    elif operation == 6:
        annealing_run[DEVICE](call)
    elif operation == 7:
        basinhopping_run[DEVICE](call)
    elif operation == 8:
        shgo_run[DEVICE](call)
    elif operation == 9:
        direct_run[DEVICE](call)
    elif operation == 10:
        brute_run[DEVICE](call)
    elif operation == 11:
        fmin_run(call)
    elif operation == 12:
        fmin_powell_run(call)
    elif operation == 13:
        fmin_bfgs_run(call)
    elif operation == 14:
        fmin_cg_run(call)
    elif operation == 15:
        fmin_ncg_run(call)
    elif operation == 16:
        fmin_l_bfgs_b_run(call)
    elif operation == 17:
        fmin_tnc_run(call)
    elif operation == 18:
        fmin_slsqp_run[DEVICE](call)
    elif operation == 19:
        fminbound_run[DEVICE](call)
    elif operation == 20:
        brent_run[DEVICE](call, False)
    elif operation == 21:
        brent_run[DEVICE](call, True)
    elif operation == 22:
        bracket_run[DEVICE](call)
    elif operation == 23:
        leastsq_run[DEVICE](call)
    elif operation == 24:
        line_search_run[DEVICE](call)
    elif operation == 25:
        approx_fprime_run[DEVICE](call)
    elif operation == 26:
        check_grad_run[DEVICE](call)
    elif operation == 27:
        rosen_run[DEVICE](call, ROSEN_VALUE)
    elif operation == 28:
        rosen_run[DEVICE](call, ROSEN_SLOPE)
    elif operation == 29:
        rosen_run[DEVICE](call, ROSEN_HESSIAN)
    elif operation == 30:
        rosen_run[DEVICE](call, ROSEN_PRODUCT)
    elif operation == 31:
        assignment_run[DEVICE](call)
    elif operation == 32:
        bounds_run(call)
    elif operation == 33:
        linear_constraint_run(call)
    elif operation == 49:
        dense_run[DEVICE](call)
    elif operation >= QUASI_NEW_FIRST:
        quasi_strategy_run(operation, call)
    elif operation >= QUASI_FIRST:
        quasi_newton_run[DEVICE](operation, call)
    elif operation >= 35:
        # broyden1, broyden2, anderson, newton_krylov, linearmixing, diagbroyden, excitingmixing: root's codes 1 .. 7
        nonlin_run[DEVICE](call, operation - 34)
    else:
        fmin_cobyla_run(call)


def optimize_search_fn_v1[DEVICE: Bool](operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                                        result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.optimize.search.v1" on the column DEVICE names (module note)."""
    try:
        if (na != SEARCH_FN_ADDRESSES or np != SEARCH_FN_INTS or nf != SEARCH_FN_FLOATS or not aa or not pp or not ff
                or not result):
            raise Error("RuntimeError: optimize search entry: the request layout differs")
        if operation < 1 or operation >= OPTIMIZE_SEARCH_OPERATION_COUNT:
            raise Error("RuntimeError: mojolearn.optimize: unknown operation " + String(operation))
        comptime if DEVICE:
            # lane w1278, FLOAT32 TENSORS FOR THE QUASI-NEWTON MATRICES (operations 43 to 48; optimize/quasi_newton_entry.mojo):
            # they compute in float64 words and read a float64 array where it lies (lane w922). A session's float32 tensor,
            # lent there (the schema's "device_read" names F32 beside F64), is widened where it lies, exactly, by one launch
            # an array (core/lent_wide.mojo), and the functions read the one form they read; before, the session brought
            # it home and the call cast it there. Two compares a call of the table; three bit tests a call of these six
            # (and operation 49, integrate.ode_solution_evaluate: its times alone, array 0; its interpolants are float32)
            if (operation > QUASI_FIRST and operation <= QUASI_LAST) or operation == 49:
                var q = f5_ints(pp)
                var lends = 1 if operation == 49 else 3
                var lent = False
                for k in range(lends):  # small-loop(the arrays these functions read in float64: at most three)
                    lent = lent or on_device(q[unsafe_offset=S_DTYPE + k])
                if lent:
                    var wide = LentWide(aa, na, pp, np)
                    for k in range(lends):  # small-loop(the same arrays)
                        if on_device(q[unsafe_offset=S_DTYPE + k]):
                            wide.array(k, S_DTYPE + k, f5_count(opt_shape(q, k)))
                    _run[DEVICE](operation, SearchCall(f5_ints(wide.aa), f5_ints(wide.pp), f5_floats(ff), result,
                                                       _name(operation)))
                    wide.keep()  # its words are read by the run above
                    return 0
        _run[DEVICE](operation, SearchCall(f5_ints(aa), f5_ints(pp), f5_floats(ff), result, _name(operation)))
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
