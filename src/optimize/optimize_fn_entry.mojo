# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE OPTIMIZE FAMILY'S TYPED FUNCTION ENTRY (lane P3-F5 FN-SCI, 2026-12-06; audit-p3-f5; docs/plans/
C_LIBRARY_PASS3_SPEC.md 4.4 "a RUN the door sequences", 5.3 user callables): the work bindings/optimize_door.mojo
does between its UNPACK and the table "mojolearn.optimize.v1" for solve_qp, linprog and minimize, and its PACK into
the result objects (QPResult with its QPInfo, OptimizeResult), as typed Mojo the generic C function call reaches
through optimize/function_rows_optimize.mojo. Python-free. The door's core bodies are CALLED (optimize/opt_run.mojo: the info
rows, statuses and messages; optimize/usermodel_objective.mojo and usermodel/lower.mojo `um_lower_file` /
`um_lower_record`: a user objective's plan; the batch rule and `_opt_admit`'s shape refusals, core/opt_batch_run.mojo,
moved out of the door with their words); the rest of the door's sequence (bindings/optimize_door.mojo:301-1202: the
settings' refusals, the bounds, the options dicts, SLSQP's constraint block, the dual PACK) is here with its words,
and THE PYTHON PASS switches the door to this file's `optimize_fn_run` and deletes its copy.

OPERATIONS: the door's OPT_DOOR_* codes: 1 solve_qp, 2 linprog, 3 minimize; and 4 linear_sum_assignment (lane w550-a6,
audit w550-a6a: SciPy's `linear_sum_assignment(cost_matrix, maximize=False)` on THE assignment body optimize/lsa_body.mojo
`lsa_min`, the one metrics.consensus_score runs, on the library's column; no family table). Its request: address 0 cost_matrix (binary64, cast by the call), int 0 its rank, ints
8 .. its extents, int 73 maximize (solve_qp's scaling slot, unread by this operation).
Lane w730: 5 minimize_scalar, 6 root_scalar, 7 brentq, 8 bisect, 9 newton (optimize/scalar_fn_entry.mojo), one chain of
evaluations each, and 10 least_squares, 11 curve_fit, 12 nnls (optimize/lsq_fn_entry.mojo), whose data-sized passes run on
the library's column; each file states its request words. minimize's BFGS, CG, Newton-CG, Powell and TNC run
the family table's operation 5 (optimize/minimize_methods_entry.mojo).
Lane w741: 13 integrate.solve_ivp (optimize/ivp_fn_entry.mojo) on the family table's operation 6: a program's initial
value problems, which use this entry's program form.

THE C FORM (core/schema/functions/optimize.json; audit-p3-f5):
  - every array is given at the CALLER'S rank ("[...]" with rank_pack / extents_pack): P (n, n) or (B, n, n), q (n,)
    or (B, n), ...; the door's batch rule (`opt_batched`) runs on those shapes, so the result is Python's: unbatched
    fields when nothing is batched ((n,) arrays and rank-0 scalars), (B, ...) for a batch, a batch of one included;
  - linprog's bounds: a rank-1 array of 2 is one (min, max) pair for every variable, an (n, 2) array a pair per
    variable (the caller's RANK decides, as Python's pair-or-sequence rule); a None side is -inf / +inf (the door's
    own value, `_bound_value`), and a NaN is refused as the door refuses it (lb <= ub);
  - minimize's args tuple is the arrays args_0, args_1 (Python's args[0], args[1], each at its rank) and the number
    args_2 (logistic's alpha); its bounds an (n, 2) array whose None side is -1e30 / +1e30 (the door's own fill,
    bindings/optimize_door.mojo:1031-1032, bit for bit); constraints a (k, n + 2) array (or one row (n + 2,)): each
    row its type (0 'eq', 1 'ineq'; -1 and 2 the same with keep_feasible, lane w838), A's row and b (scipy's dict
    convention fun(x) = A x - b, = 0 or >= 0);
  - minimize's objective: `fun` is a built-in objective's NAME only (Python's rule for a str; any other text is
    refused in Python's "unknown objective" words); a UserObjective is `user_objective`, a UserObjective
    specification's STATE HANDLE (lane misc-a, 2026-12-07: core/schema/optimize_objective.json; its construction
    lowered the saved program it names, spec 5.3, and this entry reads that plan from the state's words: was the
    TEXT path of the program), or its record (Python's tuple (int_words, float_words, parameters)) as the three arrays
    user_objective_int_words / _float_words / _parameters; exactly one form;
  - options: a dict value lent by address with its text keys (audit-p3-f2b S-DICT "aux_keys"): the numbers and the
    keys joined by chr(31). The C value holds numbers, not Python's value kinds: an int option is refused when it is
    not integral, a flag is its truth; a refusal naming the dict prints its keys, not Python's repr of its values;
  - the result is a RESULT the entry mints (audit-p3-f3b SN2 "entry_result") with Python's fields, dtypes and
    shapes: TEXT fields for status words and messages (W1C-CORE decision (a)), success a byte 0 / 1 (Python's bool),
    linprog's float fields float64 for the simplex method and float32 for PDLP (the door's `ts`).

THE REQUEST (descriptor; all words borrowed for the call):
  addresses (OPTIMIZE_FN_ADDRESSES): 0..7 the arrays (solve_qp: P q A l u; linprog: c A_ub b_ub A_eq b_eq bounds;
    minimize: x0 args_0 args_1 constraints bounds user_objective_int_words _float_words _parameters), 8 the options
    dict's numbers, 9 its keys, 10 minimize's hess_inv0 (n x n), 11 the column's optimize table (the route row's
    companion), 12 minimize's direc (n x n), 13 its scale (n), 14 its offset (n): their orders in ints 73 to 76;
    15 its initial_simplex ((n + 1) x n; its rows and columns in ints 80 and 81), 16 trust-constr's hess_init_matrix (n x n;
    its order in int 73), 17 its hess_strategy (float64; its count in int 74)
    lane w922, device memory: int I_DTYPE + k (56 on) is the dtype word of array k where the schema marks it
    "device_read" (solve_qp P q A l u; linprog c A_ub b_ub A_eq b_eq; milp c; minimize x0 args_0 args_1;
    linear_sum_assignment cost_matrix; newton x0; curve_fit xdata ydata; nnls A b). A call lent one answers its arrays there
  ints (OPTIMIZE_FN_INTS): 0..7 the arrays' ranks (minimize's program record, arrays 5 to 7: their lengths alone),
    8 + 8 k .. 15 + 8 k array k's extents, 72 max_iter (solve_qp)
    or the UserObjective state handle (minimize: 0 none), 73 scaling, 74 adaptive_rho, 75 adaptive_rho_interval,
    76 check_termination, 77 polish, 78 verbose, 79 method, 80 integrality, 81 integrality given, 82 the options'
    count, 83 its keys' bytes, 84 the UserObjective given as fun (0 none; parity-api), 85 args_2 given
  lane w747, linprog: int 79 the method word's code (_LP_*: every word its own algorithm); integrality is None
    (int 81 = 0), one int for every variable (81 = 1, the value in int 80) or an array (81 = 2: address 6, its
    count of numbers in int 84)
  floats (OPTIMIZE_FN_FLOATS): solve_qp 0..7 rho, sigma, alpha, eps_abs, eps_rel, eps_prim_inf, eps_dual_inf,
    adaptive_rho_tolerance; minimize 0 tol, 1 tol given, 2 jac, 3 jac given, 4 fun's code (-1: not given), 5 args_2,
    6 to 12 hess and its settings (_F_HESS), 13 to 15 an inner request's args (_F_INNER)

CARE: once per call: the door's checks; the l <= u admission and the dual PACK split over the problems (the door's
two loops, run across the host's workers); one table call; the RESULT's fields allocated once at their real size
(the door allocates them too). Nothing per element beyond the door's work, except one C-form copy paid only by the
callers that ask for it: linprog's float64 words narrowed to float32 for PDLP (member_convert, parallel; the door
casts its input to float32 once too). State: none."""
from std.memory import bitcast, unsafe_memcpy
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_call, native_descriptor_report
from core.host_parallel import host_parallelize
from core.host_finite_scan import host_all_finite_f64  # lane w641 (T1): linprog's finite check
from core.result_array import result_notices_append  # lane w641 (T1): minimize's OptimizeWarning notices
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_OPTIMIZE
# lane w747a: where linear_sum_assignment ran, said on a GPU library
from max.gpu.host import DeviceBuffer, DeviceContext
from optimize.device import _opt_ctx, opt_bounds_disordered, opt_input_count, opt_narrowed
# lane w922: the arrays that lie on the device
from core.device_lent import LENT_INFINITE, LENT_NAN, LentAnswers, device_view, lent_home, lent_marks, publish_words
from core.device_write import on_device
from core.member_dtypes import member_dtype_bytes
from optimize.lent_parts import I_DTYPE, LentParts, opt_bound_words
from optimize.row_answers import opt_wide_row
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_U8
from core.member_convert import member_convert
from core.result_store import ResultArray
from core.fn_f5_shared import (
    f5_companion, f5_ints, f5_floats, f5_lent, f5_rank_shape, F5IntPtr, F5FloatPtr, f5_count, f5_field, f5_text_field,
    f5_addr, f5_mint, f5_singles,
)
from core.sparse_admit import SPARSE_LAYOUT_BIT, sparse_densify, sparse_desc_read  # lane w1077: minimize's sparse constraints
from core.lent_wide import LentWide  # lane w1278: a float32 tensor lent to linprog, milp or linear_sum_assignment
from optimize.fn_shared import (
    opt_where as _where, opt_shape as _shape, OptOptions as _Options, opt_options as _options, opt_int as _opt_int,
    opt_unknown as _min_unknown, opt_objective_plan as _objective_plan, opt_one_value, opt_args, opt_with_args,
    opt_args_behind, opt_args_there, opt_with_args_laid,  # lane w1318: args that lie on the device
    A_RULE_ARGS, F_RULE_ARGS, I_ARGS, I_RULE_ARGS,
)
from optimize.opt_batch_run import (
    OptCallBatch, opt_batched, opt_tail, opt_check_dim, opt_positive, opt_nonneg, opt_admit_shape, opt_out_shape,
    OPT_MAX_WORD,
)
from optimize.words import (
    OPT_OP_QP, OPT_OP_PDLP, OPT_OP_SIMPLEX, OPT_OP_MINIMIZE, QI_LEN, LI_LEN, MI_LEN, MIN_LBFGS, MIN_NELDER_MEAD,
    MIN_SLSQP, OBJ_ROSENBROCK, OBJ_QUADRATIC, OBJ_LEAST_SQUARES, OBJ_LOGISTIC,
)
from optimize.usermodel_objective import OBJ_USER, user_variables, user_scratch
from optimize.lsa_body import lsa_min, lsa_where_it_lies
from optimize.opt_run import (
    opt_qp_info_row, opt_qp_status_text, opt_lp_info_row, opt_lp_success, opt_lp_message, opt_min_info_row,
    opt_min_message,
)
from optimize.opt_run import opt_lp_solver_row, opt_lp_mip_row  # lane w747: the solver the info row names
from optimize.words import LP_EDGE_STEP, OPT_OP_DUAL_SIMPLEX, OPT_OP_IPM, OPT_OP_MILP
from usermodel.lower import um_lower_record
from optimize.minimize_methods_entry import (
    OptMinRequest, opt_minimize_method, opt_method_name, opt_method_bounds, opt_admit_start,
)
from optimize.words import (
    MIN_BFGS, MIN_COBYLA, MIN_DOGLEG, MIN_NEWTON_CG, MIN_POWELL, MIN_TNC, MIN_TRUST_CONSTR, MIN_TRUST_EXACT,
)
from optimize.width_numbers import nnext
from optimize.quasi_strategy import (
    QY_CURVED, QY_DAMP, QY_DENOMINATOR, QY_FORM, QY_HEAD, QY_KIND, QY_LEAST, QY_ORDER, QY_SCALE, kept_words,
    strategy_whole,
)
from optimize.trust_rules_run import TrustRules
from optimize.trust_system import system_plan, system_room
from optimize.words import TF_AUGMENTED, TF_NORMAL, TF_QR, TF_SVD
from optimize.difference_body import DF_EQ_JAC, DF_HESS, DF_IQ_JAC, DIFF_EXACT, DIFF_KEPT
from optimize.difference_body import DF_EQ_HESS, DF_IQ_HESS, DIFF_COMPLEX, asked_scheme  # lane w1254
from optimize.minimize_methods_entry import HESS_CS_ASKED
from optimize.value_objects import constraint_ignored, rule_programs
from optimize.start_test_body import START_OUTSIDE, START_ROW_BROKEN
from optimize.words import HELD_OUTSIDE, ROW_EQUAL, ROW_EQUAL_ASKED, ROW_LEAST, ROW_LEAST_HELD
from checks.numerics import _nd_nan
from optimize.scalar_fn_entry import scalar_fn_run, OPTIMIZE_FN_BRENTH, SCALAR_FN_FIRST, SCALAR_FN_LAST
from optimize.lsq_fn_entry import lsq_fn_run, LSQ_FN_FIRST, LSQ_FN_LAST
from optimize.ivp_fn_entry import odeint_run, solve_ivp_run, OPTIMIZE_FN_ODEINT, OPTIMIZE_FN_SOLVE_IVP
from optimize.sensitivity_entry import OPTIMIZE_FN_SENSITIVITY, sensitivity_run
from optimize.robust_entry import OPTIMIZE_FN_ROBUST, robust_run
from optimize.shooting_entry import OPTIMIZE_FN_SHOOTING, shooting_run  # lane S2
from optimize.stiff_call import OPTIMIZE_FN_SOLVE_IVP_VJP, stiff_vjp_run  # lane S11
from optimize.ode_solver_entry import (
    ode_dense_evaluate, ode_dense_output, ode_solver_start, ode_solver_step, OPTIMIZE_FN_ODE_DENSE,
    OPTIMIZE_FN_ODE_EVALUATE, OPTIMIZE_FN_ODE_START, OPTIMIZE_FN_ODE_STEP,
)
from optimize.ode_class_entry import ODE_CLASS_FIRST, ODE_CLASS_LAST, ode_class_run
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST  # lane w750: SLSQP with program constraints
from optimize.fn_shared import opt_mint_noted, opt_put, opt_put_column
from optimize.opt_run import opt_min_status
from optimize.free_fn_run import FreeProblem, free_minimize, opt_free_method
from optimize.rules_body import rules_row
from optimize.row_answers import RowAnswers, opt_rows_launch  # lane w1318: x and jac of a lent call stay on the device
from optimize.rules_fn_run import (
    RuledAnswer, RuledProblem, ruled_asked_run, ruled_run, ruled_told, starts_asked_held, starts_broken, starts_held,
)
from optimize.value_objects import RulePrograms
from optimize.words import BOUNDED_EACH, MI_ITER, MI_NFEV
from optimize.iterates_run import opt_iterates, opt_one_start
from optimize.asked_run import AskedObjective, asked_matrix_of, asked_minimize, asked_objective_of, asked_product_of  # lane w1245
from optimize.asked_run import asked_calls  # lane w1418: a hessp whose own program calls the library
from optimize.table_device import opt_min_per  # lane w1434: handed to the rounds, which compile no method
from optimize.asked_methods_run import AskedAnswers, KeptIterates, asked_simplex_solve  # lane w1264
from usermodel.lower import um_plan_header
from usermodel.words import UH_D, UH_OUTN, UH_SLOTS, uh_in_size
from optimize.difference_body import DIFF_ASKED, DIFF_GIVEN  # lane w1354: minimize's hessp
from optimize.given_product import plan_with_product
from optimize.fn_shared import opt_objective_record  # lane w1432: hess as a program
from optimize.hessian_program import hessian_lowered
from optimize.words import MIN_TRUST_KRYLOV, MIN_TRUST_NCG

comptime OPTIMIZE_FN_ABI = "mojolearn.optimize.functions.v1"
comptime OPTIMIZE_FN_OPERATION_COUNT = 36
comptime OPTIMIZE_FN_ADDRESSES = 18
comptime OPTIMIZE_FN_INTS = 86
comptime OPTIMIZE_FN_FLOATS = 16
comptime OPTIMIZE_FN_OPERATIONS = "1 solve_qp -;2 linprog -;3 minimize -;4 linear_sum_assignment -;5 minimize_scalar -;6 root_scalar -;7 brentq -;8 bisect -;9 newton -;10 least_squares -;11 curve_fit -;12 nnls -;13 solve_ivp -;14 milp -;15 odeint -;16 brenth -;17 ridder -;18 toms748 -;19 ode_solver_start -;20 ode_step -;21 ode_dense_output -;22 ode_dense_evaluate -;23 forward_sensitivity -;24 ode_solution_ends -;25 ode_integrator -;26 ode_initial_value -;27 ode_parameters -;28 ode_integrate -;29 ode_successful -;30 ode_return_code -;31 ode_new -;32 ode_solout -;33 minimize_robust -;34 multiple_shooting -;35 solve_ivp_vjp -"
#: audit w550-a6a: linear_sum_assignment (no family table; module note)
comptime OPTIMIZE_FN_LSA = 4
#: linear_sum_assignment's maximize (solve_qp's scaling slot, unread by operation 4)
comptime _I_MAXIMIZE = 73

#: minimize's UserObjective state handle (lane misc-a: solve_qp's max_iter slot, unread by minimize; 0: none)
comptime _I_OBJECTIVE = 72
#: parity-api (2026-12-09): the UserObjective given as `fun` itself (Python's minimize(UserObjective(...), x0): the
#: union's estimator form, core/schema/functions/optimize.json; 0: none). Was unused (the user_objective text's bytes)
comptime _I_FUN_OBJECTIVE = 84
comptime _A_TABLE = 11
#: lane w730a: minimize's array options and, in solve_qp's int slots that minimize does not read, their orders
comptime _A_HESS_INV0 = 10
comptime _A_DIREC = 12
comptime _A_SCALE = 13
comptime _A_OFFSET = 14
comptime _I_HESS_INV0 = 73
comptime _I_DIREC = 74
comptime _I_SCALE = 75
comptime _I_OFFSET = 76
#: lane w795: Nelder-Mead's initial_simplex, and in linprog's two integrality slots its rows and columns
comptime _A_SIMPLEX = 15
comptime _I_SIMPLEX_ROWS = 80
comptime _I_SIMPLEX_COLS = 81
#: lane w750: the programs of minimize's equality and inequality constraints (solve_qp's polish and verbose slots,
#: unread by minimize; 0: none)
comptime _I_EQ_PROGRAM = 77
#: trust-constr's factorization_method (`_factor_of`), in the extents of array 5, whose length alone (int 5) minimize reads
comptime _I_FACTOR = 48
#: lane w1354: minimize's hessp, a UserObjective's state (0: none)
comptime _I_HESSP = 49
#: lane w1432: minimize's hess as a program of the whole matrix, a UserObjective's state (0: none)
comptime _I_HESS = 50
#: the dtype word of array 3, minimize's constraints: whether they are a sparse matrix
comptime _I_ROWS_DTYPE = I_DTYPE + 3
comptime _I_MAX_ITER = 72
comptime _I_SCALING = 73
comptime _I_ADAPTIVE = 74
comptime _I_INTERVAL = 75
comptime _I_CHECK = 76
comptime _I_POLISH = 77
#: linprog's simplex_dual_edge_weight_strategy: 0 None, else 1 + words.mojo LP_EDGE_*
comptime _I_EDGE = 77
comptime _I_VERBOSE = 78
comptime _I_METHOD = 79
comptime _I_INTEGRALITY = 80
comptime _I_INTEGRALITY_GIVEN = 81
#: lane w747: linprog's integrality as an array (minimize's seventh array slot, which linprog does not read) and its
#: count of numbers (minimize's UserObjective word, the same)
comptime _A_INTEGRALITY = 6
comptime _I_INTEGRALITY_COUNT = 84
comptime _I_ALPHA_GIVEN = 85
comptime _F_TOL = 0
comptime _F_TOL_GIVEN = 1
comptime _F_JAC = 2
comptime _F_JAC_GIVEN = 3
comptime _F_FUN = 4
comptime _F_ALPHA = 5
#: lane w813, trust-constr's kept Hessian: hess (0 none, 1 BFGS, 2 SR1, 3 to 5 '2-point', '3-point', 'cs'), damp_update,
#: min_curvature given and its value, min_denominator, init_scale's form (0 'auto', 1 a number) and number; its matrix, whose
#: order is hess_inv0's int
comptime _F_HESS = 6
comptime _F_HESS_DAMP = 7
comptime _F_HESS_CURVATURE = 8
comptime _F_HESS_DENOMINATOR = 10
comptime _F_HESS_INIT = 11
comptime _F_INNER = 14  # 1: optimize/inner_call.mojo made the request: addresses 6 and 7 are args, not a program's record
comptime _A_HESS_MATRIX = 16
comptime _A_STRATEGY = 17  # a BFGS or SR1 object's `strategy`, its count in direc's int (_I_DIREC: no method takes both)


@always_inline
def _inf32() -> Float32:
    return bitcast[DType.float32](UInt32(0x7F800000))


@always_inline
def _inf64() -> Float64:
    return bitcast[DType.float64](UInt64(0x7FF0000000000000))


def _admitted(q: F5IntPtr, k: Int, what: String, where: String) raises -> List[Int]:
    """Array k's shape with the door's `_opt_admit` refusals (rank 1 to 3, not empty, no dimension too large)."""
    var shape = _shape(q, k)
    opt_admit_shape(shape, what, where)
    return shape^


# (the options dicts, a caller's shape and a UserObjective's plan: optimize/fn_shared.mojo)


@always_inline
def _rank(is_batch: Bool) -> Int:
    return 1 if is_batch else 0


def _per_problem(is_batch: Bool, B: Int) -> List[Int]:
    """A per-problem field's shape: (B,) for a batch, a scalar (rank 0) for one problem (Python's float / int)."""
    if is_batch:
        return List[Int](length=1, fill=B)
    return List[Int]()


# ---------------------------------------------------------------- arrays that lie on the device (lane w922)


@always_inline
def _lent_bit(q: F5IntPtr, k: Int, slot: Int) -> Int:
    """Bit `slot` of an operation's lent word (words.mojo OW_LENT) when array k of the request lies on the device, else 0."""
    return 1 << slot if on_device(q[unsafe_offset=I_DTYPE + k]) else 0


def _no_bound(mut ints: List[Int]):
    """The lent words behind OW_LENT of an operation that takes no program."""
    opt_bound_words(ints, LentParts())


struct _Answers(Movable):
    """The array answers of one table operation: host fields, or, where the call was lent an array, fields whose words the
    device run writes and publishes where they stay (core/device_lent.mojo). `there.give_into` ends both."""
    var there: LentAnswers

    def __init__(out self, lent: Bool):
        self.there = LentAnswers(lent)

    def field(mut self, mut fields: List[ResultArray], var name: String, dtype: Int, shape: List[Int]) raises -> Int:
        """The RESULT's next field; the address the operation writes it at. One of no element is a host field."""
        var count = f5_count(shape)
        if self.there.there and count > 0:
            return self.there.make(name^, dtype, shape, count * member_dtype_bytes(dtype), len(fields))
        fields.append(f5_field(name^, dtype, shape, False))
        return f5_addr(fields[len(fields) - 1])


# ---------------------------------------------------------------- solve_qp


def _qp(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, table: NativeDescriptorCall, result: Int) raises:
    """The door's `_opt_qp` (:301-478), in its order: the settings, then P, q, A, l, u."""
    var where = _where("solve_qp")
    var rho = f[unsafe_offset=0]
    var sigma = f[unsafe_offset=1]
    var alpha = f[unsafe_offset=2]
    var eps_abs = f[unsafe_offset=3]
    var eps_rel = f[unsafe_offset=4]
    var eps_pinf = f[unsafe_offset=5]
    var eps_dinf = f[unsafe_offset=6]
    var tol = f[unsafe_offset=7]
    var max_iter = q[unsafe_offset=_I_MAX_ITER]
    var scaling = q[unsafe_offset=_I_SCALING]
    var adaptive = q[unsafe_offset=_I_ADAPTIVE] != 0
    var interval = q[unsafe_offset=_I_INTERVAL]
    var check = q[unsafe_offset=_I_CHECK]
    opt_positive(rho, "rho", where)
    opt_positive(sigma, "sigma", where)
    if not (alpha > Float64(0) and alpha < Float64(2)):
        raise Error("ValueError: " + where + ": alpha must be in (0, 2), got " + String(alpha))
    opt_nonneg(eps_abs, "eps_abs", where)
    opt_nonneg(eps_rel, "eps_rel", where)
    if eps_abs == Float64(0) and eps_rel == Float64(0):
        raise Error("ValueError: " + where + ": eps_abs and eps_rel cannot both be zero")
    opt_nonneg(eps_pinf, "eps_prim_inf", where)
    opt_nonneg(eps_dinf, "eps_dual_inf", where)
    if max_iter < 1 or max_iter > 16777216:
        raise Error("ValueError: " + where + ": max_iter must be in [1, 16777216], got " + String(max_iter))
    if scaling < 0 or scaling > 100:
        raise Error("ValueError: " + where + ": scaling must be in [0, 100], got " + String(scaling))
    if interval < 1:
        raise Error("ValueError: " + where + ": adaptive_rho_interval must be a positive count of iterations, got "
                    + String(interval) + " (OSQP's 0 chooses it from the setup time; here the schedule never reads"
                    + " a clock: give a count, default 25)")
    if not (tol >= Float64(1)):
        raise Error("ValueError: " + where + ": adaptive_rho_tolerance must be at least 1, got " + String(tol))
    if check < 0:
        raise Error("ValueError: " + where + ": check_termination must be nonnegative, got " + String(check))
    if q[unsafe_offset=_I_VERBOSE] != 0:
        raise Error("NotImplementedError: " + where + ": verbose=True is not available; the result's info "
                    + "attribute holds what osqp prints")
    var batch = OptCallBatch()
    var P = _admitted(q, 0, "P", where)
    var qs = _admitted(q, 1, "q", where)
    var bP = opt_batched(P, 2, batch, "P", where)
    var bq = opt_batched(qs, 1, batch, "q", where)
    var n = opt_tail(qs, 0, bq)
    opt_check_dim(opt_tail(P, 0, bP), n, "P's rows", where)
    opt_check_dim(opt_tail(P, 1, bP), n, "P's columns", where)
    var has_a = a[unsafe_offset=2] != 0
    if not has_a and (a[unsafe_offset=3] != 0 or a[unsafe_offset=4] != 0):
        raise Error("ValueError: " + where + ": l and u need A")
    var stub = List[Float32](length=1, fill=Float32(0))
    var m = 0
    var bA = False
    var bl = False
    var bu = False
    var A_addr = a[unsafe_offset=2] if has_a else Int(stub.unsafe_ptr())
    var l_addr = a[unsafe_offset=3] if a[unsafe_offset=3] != 0 else Int(stub.unsafe_ptr())
    var u_addr = a[unsafe_offset=4] if a[unsafe_offset=4] != 0 else Int(stub.unsafe_ptr())
    var fill_lo = List[Float32]()
    var fill_hi = List[Float32]()
    if has_a:
        # the door admits A, l and u (`_opt_admit_or_stub`) before their batch checks
        var A = _admitted(q, 2, "A", where)
        var l = List[Int]()
        var u = List[Int]()
        if a[unsafe_offset=3] != 0:
            l = _admitted(q, 3, "l", where)
        if a[unsafe_offset=4] != 0:
            u = _admitted(q, 4, "u", where)
        bA = opt_batched(A, 2, batch, "A", where)
        m = opt_tail(A, 0, bA)
        opt_check_dim(opt_tail(A, 1, bA), n, "A's columns", where)
        if a[unsafe_offset=3] == 0:
            fill_lo = List[Float32](length=max(m, 1), fill=-_inf32())
            l_addr = Int(fill_lo.unsafe_ptr())
        else:
            bl = opt_batched(l, 1, batch, "l", where)
            opt_check_dim(opt_tail(l, 0, bl), m, "l", where)
        if a[unsafe_offset=4] == 0:
            fill_hi = List[Float32](length=max(m, 1), fill=_inf32())
            u_addr = Int(fill_hi.unsafe_ptr())
        else:
            bu = opt_batched(u, 1, batch, "u", where)
            opt_check_dim(opt_tail(u, 0, bu), m, "u", where)
    var is_batch = batch.size >= 0
    var B = batch.size if is_batch else 1
    if B < 1:
        raise Error("ValueError: " + where + ": the batch is empty")
    var lent = 0  # lane w922: bit k: array k (P, q, A, l, u) lies on the device
    for k in range(5):  # small-loop(the five arrays: one bit test each)
        lent |= _lent_bit(q, k, k)
    if m > 0:
        _qp_bounds(l_addr, u_addr, m if bl else 0, m if bu else 0, B, m, lent, where)
    var ints: List[Int] = [n, m, B, max_iter, check, scaling, 1 if adaptive else 0, interval, n * n if bP else 0,
                           n if bq else 0, m * n if bA else 0, m if bl else 0, m if bu else 0,
                           1 if q[unsafe_offset=_I_POLISH] != 0 else 0]
    if B * max(n * n, m * n) > OPT_MAX_WORD and (bP or bA):
        raise Error("ValueError: " + where + ": the batch's matrices hold more than " + String(OPT_MAX_WORD)
                    + " words; split the batch")
    var floats: List[Float64] = [rho, sigma, alpha, eps_abs, eps_rel, eps_pinf, eps_dinf, tol]
    var fields = List[ResultArray]()
    var made = _Answers(lent != 0)
    var x_addr = made.field(fields, "x", MEMBER_F32, opt_out_shape(is_batch, B, n))
    var y_addr = made.field(fields, "y", MEMBER_F32, opt_out_shape(is_batch, B, m))
    if m == 0:
        y_addr = x_addr  # never written: a stand-in the table's address test takes
    var info = List[Float32](length=B * QI_LEN, fill=Float32(0))
    if lent != 0:
        ints.append(lent | 1 << 5 | (1 << 6 if m > 0 else 0))
        _no_bound(ints)
    _ = native_descriptor_call(table, OPT_OP_QP, [a[unsafe_offset=0], a[unsafe_offset=1], A_addr, l_addr, u_addr, x_addr, y_addr,
                                                  Int(info.unsafe_ptr())], ints, floats)
    _ = len(stub)
    _ = len(fill_lo)
    _ = len(fill_hi)
    # PACK: QPInfo's fields (the door's rows: opt_qp_info_row; unbatched: rank-0 fields of the same words)
    var one = _per_problem(is_batch, B)
    var codes = f5_field("status_val", MEMBER_I32, one, False)
    var iters = f5_field("iter", MEMBER_I32, one, False)
    var objs = f5_field("obj_val", MEMBER_F32, one, False)
    var pris = f5_field("pri_res", MEMBER_F32, one, False)
    var duas = f5_field("dua_res", MEMBER_F32, one, False)
    var rhos = f5_field("rho_estimate", MEMBER_F32, one, False)
    var polished = f5_field("status_polish", MEMBER_I32, one, False)
    var texts = List[String]()
    var at = Int(info.unsafe_ptr())
    for t in range(B):  # driver-loop: over the problems of the batch (PACK of the info rows)
        var code = opt_qp_info_row(at, t, f5_addr(codes), f5_addr(iters), f5_addr(objs), f5_addr(pris),
                                   f5_addr(duas), f5_addr(rhos), f5_addr(polished))
        texts.append(opt_qp_status_text(code))
    _ = len(info)
    fields.append(f5_text_field("status", texts, _rank(is_batch)))
    fields.append(codes^)
    fields.append(iters^)
    fields.append(objs^)
    fields.append(pris^)
    fields.append(duas^)
    fields.append(rhos^)
    fields.append(polished^)
    made.there.give_into(fields)
    f5_mint(fields^, result)


def _qp_bounds(l_addr: Int, u_addr: Int, sl: Int, su: Int, B: Int, m: Int, lent: Int, where: String) raises:
    """`_check_bounds` of bounds that may lie on the device (lane w922; bits 3 and 4 of `lent`): the test is one launch
    there, and only bounds it refuses are brought home, for the refusal's row and problem."""
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if (lent >> 3) & 3 != 0:
            var l_there = (lent >> 3) & 1 != 0
            var u_there = (lent >> 4) & 1 != 0
            if not opt_bounds_disordered(l_addr, l_there, u_addr, u_there, sl, su, B, m):
                return
            var lo = List[Float32]()
            var hi = List[Float32]()
            if l_there:
                lo = lent_home(l_addr, opt_input_count(sl, m, B))
            if u_there:
                hi = lent_home(u_addr, opt_input_count(su, m, B))
            _check_bounds(Int(lo.unsafe_ptr()) if l_there else l_addr, Int(hi.unsafe_ptr()) if u_there else u_addr, sl, su,
                          B, m, where)
            _ = len(lo)  # read through their addresses by the scan
            _ = len(hi)
            return
    _check_bounds(l_addr, u_addr, sl, su, B, m, where)


def _check_bounds(l_addr: Int, u_addr: Int, sl: Int, su: Int, B: Int, m: Int, where: String) raises:
    """osqp's data check, l <= u row by row (a NaN bound is refused with it), in the door's words for the FIRST
    failing (problem, row); the problems are scanned across the host's workers (the door's driver loop, split)."""
    var first = List[Int](length=B, fill=-1)
    var fa = Int(first.unsafe_ptr())

    def _scan(t: Int) {imm l_addr, imm u_addr, imm sl, imm su, imm m, imm fa}:
        var lp = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=l_addr)
        var up = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=u_addr)
        var dst = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=fa)
        for i in range(m):  # admission: the rows of one problem
            if not (lp[unsafe_offset=t * sl + i] <= up[unsafe_offset=t * su + i]):
                dst[unsafe_offset=t] = i
                return

    host_parallelize(_scan, B, 2 * B * m)
    for t in range(B):  # small-loop(one word per problem: the first failing one)
        if first[t] >= 0:
            raise Error("ValueError: " + where + ": lower bound must be lower than or equal to upper bound (row "
                        + String(first[t]) + " of problem " + String(t) + ")")
    _ = len(first)


# ---------------------------------------------------------------- linprog


#: linprog's method words (core/schema/functions/optimize.json `method` spellings; lane w747: every word its own
#: algorithm): 'simplex' / 'revised simplex' the primal simplex method, 'pdlp', 'highs-ds' the dual simplex method,
#: 'highs-ipm' / 'interior-point' the interior-point method, 'highs' the choice below
comptime _LP_PRIMAL = 0
comptime _LP_PDLP = 1
comptime _LP_DUAL = 2
comptime _LP_IPM = 3
comptime _LP_HIGHS = 4


def _lp_method_name(method: Int) -> String:
    if method == _LP_PRIMAL:
        return "simplex"
    if method == _LP_PDLP:
        return "pdlp"
    if method == _LP_DUAL:
        return "highs-ds"
    if method == _LP_IPM:
        return "highs-ipm"
    return "highs"


struct _LpOptions(Movable):
    var maxiter: Int
    var limited: Bool    # maxiter was given
    var tol: Float64
    var primal: Float64  # phase 1's tolerance (lane w741: HiGHS's two names; `tol` sets both)
    var gap: Float64     # the interior-point method's ipm_optimality_tolerance (lane w747)
    var largest: Bool    # the primal simplex method's bland=False: the most negative reduced cost enters
    var crossover: Bool  # the interior-point method's run_crossover (HiGHS's default: on)
    var mip_gap: Float64  # the integer programs' mip_rel_gap (HiGHS's default 1e-4) and node limit (lane w747)
    var nodes: Int
    var mip_key: String   # the integer programs' option that was given ("" none): refused without an integer variable
    var eps_abs: Float64
    var eps_rel: Float64
    var scaling: Int
    var check: Int
    var step: Float64
    var suff: Float64
    var nec: Float64
    var art: Float64
    var smooth: Float64

    def __init__(out self, simplex: Bool):
        """The door's `LpOptions` defaults."""
        self.maxiter = 5000 if simplex else 20000
        self.limited = False
        self.tol = Float64(1e-9)
        self.primal = Float64(1e-9)
        self.gap = Float64(1e-8)
        self.largest = False
        self.crossover = True
        self.mip_gap = Float64(1e-4)
        self.nodes = 1000000
        self.mip_key = String("")
        self.eps_abs = Float64(1e-4)
        self.eps_rel = Float64(1e-4)
        self.scaling = 10
        self.check = 64
        # PDLP's first step is 1 / max |K_ij| (optimize/lp_body.mojo R4); step_size_factor multiplies that first step
        self.step = Float64(1.0)
        self.suff = Float64(0.2)
        self.nec = Float64(0.8)
        self.art = Float64(0.36)
        self.smooth = Float64(0.5)


def _lp_options(v: _Options, method: Int, where: String) raises -> _LpOptions:
    """The door's `_lp_options` (:567-647) over the lent dict, its keys, refusals and ranges. `method` is the
    method word's code (_LP_*): an option that belongs to another method is refused in words, never taken unread."""
    var simplex = method != _LP_PDLP  # a float64 method (the simplex methods and the interior-point one)
    var o = _LpOptions(simplex)
    if method == _LP_IPM:
        # HiGHS's own defaults: primal_feasibility_tolerance and dual_feasibility_tolerance 1e-7,
        # ipm_optimality_tolerance 1e-8 (the struct's); an interior-point method takes tens of iterations
        o.maxiter = 1000
        o.tol = Float64(1e-7)
        o.primal = Float64(1e-7)
    if not v.given:
        return o^
    var seen = 0
    var k = v.find("maxiter", seen)
    if k >= 0:
        o.maxiter = _opt_int(v.values[k], "options['maxiter']", where)
        o.limited = True
    k = v.find("disp", seen)
    if k >= 0 and v.values[k] != 0.0:
        raise Error("NotImplementedError: " + where + ": options['disp']=True is not available")
    if simplex:
        k = v.find("tol", seen)
        if k >= 0:
            o.tol = v.values[k]
            o.primal = v.values[k]
            o.gap = v.values[k]  # scipy's legacy 'interior-point' has the one tolerance
        # lane w741: the names of scipy's HiGHS options
        k = v.find("dual_feasibility_tolerance", seen)
        if k >= 0:
            o.tol = v.values[k]
        k = v.find("primal_feasibility_tolerance", seen)
        if k >= 0:
            o.primal = v.values[k]
        k = v.find("time_limit", seen)
        if k >= 0 and v.values[k] != _inf64():
            raise Error("NotImplementedError: " + where + ": options['time_limit'] is not available: where a clock "
                        + "stops a solve differs from machine to machine; options['maxiter'] limits it the same way "
                        + "on every one")
        k = v.find("ipm_optimality_tolerance", seen)
        if k >= 0:
            # lane w747: the interior-point method reads it; a simplex method has no such test, so the option is
            # refused there instead of being taken and left unread
            if method != _LP_IPM:
                raise Error("NotImplementedError: " + where + ": options['ipm_optimality_tolerance'] is read by the "
                            + "interior-point method only: use method='highs-ipm' (method '"
                            + _lp_method_name(method) + "' runs a simplex method)")
            o.gap = v.values[k]
        k = v.find("run_crossover", seen)
        if k >= 0:
            # HiGHS's option of its interior-point solver: the interior answer moved to a vertex (its default)
            if method != _LP_IPM:
                raise Error("NotImplementedError: " + where + ": options['run_crossover'] is read by the "
                            + "interior-point method only: use method='highs-ipm' (method '"
                            + _lp_method_name(method) + "' answers a vertex already)")
            o.crossover = v.values[k] != 0.0
        # lane w747: the integer programs' options (the caller refuses them when integrality names no integer
        # variable: `_linprog`)
        k = v.find("mip_rel_gap", seen)
        if k >= 0:
            o.mip_gap = v.values[k]
            o.mip_key = String("mip_rel_gap")
        k = v.find("mip_max_nodes", seen)
        if k >= 0:
            o.nodes = _opt_int(v.values[k], "options['mip_max_nodes']", where)
            o.mip_key = String("mip_max_nodes")
        k = v.find("simplex_dual_edge_weight_strategy", seen)
        if k >= 0:
            raise Error("TypeError: " + where + ": simplex_dual_edge_weight_strategy is a word and the options hold numbers: "
                        + "give it as linprog's own argument, simplex_dual_edge_weight_strategy='devex'")
        # lane w741a: scipy's own default is presolve=True; a presolve shortens a solve and never changes its optimum,
        # so either value is taken and the problem is solved as given (the option's documentation says so)
        _ = v.find("presolve", seen)
        k = v.find("bland", seen)
        if k >= 0 and method != _LP_PRIMAL:
            raise Error("NotImplementedError: " + where + ": options['bland'] is an option of method='simplex' "
                        + "only (method '" + _lp_method_name(method) + "' has its own pivot rule)")
        if k >= 0 and v.values[k] == 0.0:
            o.largest = True
    else:
        k = v.find("eps_optimal_absolute", seen)
        if k >= 0:
            o.eps_abs = v.values[k]
        k = v.find("eps_optimal_relative", seen)
        if k >= 0:
            o.eps_rel = v.values[k]
        k = v.find("l_inf_ruiz_iterations", seen)
        if k >= 0:
            o.scaling = _opt_int(v.values[k], "options['l_inf_ruiz_iterations']", where)
        k = v.find("major_iteration_frequency", seen)
        if k >= 0:
            o.check = _opt_int(v.values[k], "options['major_iteration_frequency']", where)
        k = v.find("step_size_factor", seen)
        if k >= 0:
            o.step = v.values[k]
        k = v.find("sufficient_reduction_for_restart", seen)
        if k >= 0:
            o.suff = v.values[k]
        k = v.find("necessary_reduction_for_restart", seen)
        if k >= 0:
            o.nec = v.values[k]
        k = v.find("artificial_restart_threshold", seen)
        if k >= 0:
            o.art = v.values[k]
        k = v.find("primal_weight_update_smoothing", seen)
        if k >= 0:
            o.smooth = v.values[k]
    if seen != len(v.keys):
        raise Error("ValueError: " + where + ": unknown key in options " + v.keys_text() + " for method '"
                    + _lp_method_name(method) + "'")
    if o.maxiter < 0 or o.maxiter > 16777216:
        raise Error("ValueError: " + where + ": options['maxiter'] must be in [0, 16777216], got " + String(o.maxiter))
    var dual_name = String("options['tol']")
    if v.has("dual_feasibility_tolerance"):
        dual_name = String("options['dual_feasibility_tolerance']")
    opt_positive(o.tol, dual_name, where)
    opt_positive(o.primal, "options['primal_feasibility_tolerance']", where)
    opt_positive(o.gap, "options['ipm_optimality_tolerance']", where)
    opt_nonneg(o.mip_gap, "options['mip_rel_gap']", where)
    if o.nodes < 1 or o.nodes > 16777216:
        raise Error("ValueError: " + where + ": options['mip_max_nodes'] must be in [1, 16777216], got "
                    + String(o.nodes))
    opt_nonneg(o.eps_abs, "options['eps_optimal_absolute']", where)
    opt_nonneg(o.eps_rel, "options['eps_optimal_relative']", where)
    if o.scaling < 0 or o.scaling > 100:
        raise Error("ValueError: " + where + ": options['l_inf_ruiz_iterations'] must be in [0, 100]")
    if o.check < 1:
        raise Error("ValueError: " + where + ": options['major_iteration_frequency'] must be at least 1")
    if not (o.step > Float64(0) and o.step <= Float64(1)):
        raise Error("ValueError: " + where + ": options['step_size_factor'] must be in (0, 1], got " + String(o.step))
    if not (o.suff > Float64(0) and o.suff <= o.nec and o.nec < Float64(1)):
        raise Error("ValueError: " + where + ": the restart reductions need 0 < sufficient <= necessary < 1")
    if not (o.art > Float64(0) and o.art <= Float64(1)):
        raise Error("ValueError: " + where + ": options['artificial_restart_threshold'] must be in (0, 1]")
    if not (o.smooth >= Float64(0) and o.smooth <= Float64(1)):
        raise Error("ValueError: " + where + ": options['primal_weight_update_smoothing'] must be in [0, 1]")
    return o^


def _lp_bounds(a: F5IntPtr, q: F5IntPtr, n: Int, mut lo: List[Float64], mut hi: List[Float64],
               where: String) raises:
    """The door's `_lp_bounds` (:496-528) over the C form (module note): absent is scipy's (0, None) for every
    variable; the caller's RANK decides one pair (rank 1, two values) from a pair per variable (rank 2, (n, 2)); a
    None side is -inf / +inf as given (the door's `_bound_value`); every value then goes through the door's check,
    so a NaN is refused as Python refuses it."""
    lo = List[Float64](length=n, fill=Float64(0))
    hi = List[Float64](length=n, fill=_inf64())
    if a[unsafe_offset=5] == 0:
        return
    var shape = _shape(q, 5)
    var src = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=5])
    var rank = len(shape)
    if rank == 1 and shape[0] == 2:
        var x = src[unsafe_offset=0]
        var y = src[unsafe_offset=1]
        for j in range(n):  # small-loop(the variables: one pair for each, the door's loop)
            lo[j] = x
            hi[j] = y
    elif rank == 1 or rank == 2:
        # a sequence of pairs: its length first, then each item a pair (a rank-1 array's items are numbers)
        if shape[0] != n:
            raise Error("ValueError: " + where + ": bounds has " + String(shape[0]) + " pairs for " + String(n)
                        + " variables")
        if rank == 1 or shape[1] != 2:
            raise Error("ValueError: " + where + ": bounds[0] must be a (min, max) pair")
        for j in range(n):  # small-loop(the variables' pairs, the door's admission)
            lo[j] = src[unsafe_offset=2 * j]
            hi[j] = src[unsafe_offset=2 * j + 1]
    else:
        raise Error("TypeError: " + where + ": bounds must be a (min, max) pair or a sequence of pairs, got an array of"
                    + " rank " + String(rank))
    for j in range(n):  # small-loop(the variables, the door's admission)
        if not (lo[j] <= hi[j]) or lo[j] == _inf64() or hi[j] == -_inf64():
            raise Error("ValueError: " + where + ": invalid bounds for variable " + String(j) + ": ("
                        + String(lo[j]) + ", " + String(hi[j]) + ")")


def _narrow(src: Int, count: Int) raises -> List[Float32]:
    """PDLP reads float32 words: the C form's float64 array narrowed once (member_convert, parallel)."""
    var dst = List[Float32](length=max(count, 1), fill=Float32(0))
    if count > 0:
        member_convert(src, MEMBER_F64, count, Int(dst.unsafe_ptr()), MEMBER_F32, 1, count, False)
    return dst^


struct _Narrow(Movable):
    """One of linprog's arrays as the float32 words PDLP reads: the host's (`_narrow`), or, of an array on the device, words
    there (optimize/device.mojo `opt_narrowed`), held to the end of the call."""
    var host: List[Float32]
    var there: List[DeviceBuffer[DType.float32]]

    def __init__(out self, src: Int, count: Int, lent: Bool) raises:
        self.host = List[Float32]()
        self.there = List[DeviceBuffer[DType.float32]]()
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            if lent:
                self.there.append(opt_narrowed(src, count))
                return
        self.host = _narrow(src, count)

    def at(self) -> Int:
        return Int(self.there[0].unsafe_ptr()) if len(self.there) > 0 else Int(self.host.unsafe_ptr())

    def keep(self):
        """Named after the call that reads the words."""
        pass


def _finite64(address: Int, count: Int, there: Bool) raises -> Bool:
    """Whether `count` float64 numbers are finite: the host's scan, or `lent_marks` over the words on the device."""
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if there:
            return (lent_marks[DType.uint64](_opt_ctx(), address, count) & (LENT_NAN | LENT_INFINITE)) == 0
    return host_all_finite_f64(f5_floats(address), count)


def _lp_finite(a: F5IntPtr, slot: Int, count: Int, name: String, there: Bool) raises:
    """lane w641 (T1): SciPy's refusal of a non-finite linprog array (its words; the float64 words the call cast).
    One parallel scan, or one launch where the array lies on the device (`there`)."""
    if count > 0 and not _finite64(a[unsafe_offset=slot], count, there):
        raise Error("ValueError: Invalid input for linprog: " + name + " must not contain values inf, nan, or None")


def _lp_integrality_value(v: Float64, where: String) raises:
    """One value of integrality: scipy's 0 (continuous), 1 (integer), 2 (semi-continuous: 0, or within the bounds)
    and 3 (semi-integer: 0, or an integer within the bounds) are served (2 and 3 since lane w747a: the branch and
    bound branches on the gap between 0 and the lower bound, optimize/milp_body.mojo B1 / B3); anything else in
    scipy's words."""
    if v == 0.0 or v == 1.0 or v == 2.0 or v == 3.0:
        return
    # scipy/optimize/_milp.py:91-92, its words
    raise Error("ValueError: `integrality` must contain integers 0-3 and be broadcastable to `c.shape`.")


def _lp_semi_bounds(integer: List[Float64], lo: List[Float64], where: String) raises:
    """A semi-continuous or semi-integer variable (integrality 2 or 3) is 0 or within its bounds: its lower bound
    is 0 or more (HiGHS's own condition), refused in words otherwise. Once per call, over the variables."""
    for j in range(len(integer)):  # small-loop(the variables, admitted once per call)
        if integer[j] >= 2.0 and not (lo[j] >= 0.0):
            raise Error("ValueError: " + where + ": variable " + String(j) + " is semi-continuous or semi-integer "
                        + "(integrality " + String(Int(integer[j])) + "): its lower bound must be 0 or more, got "
                        + String(lo[j]))


def _linprog(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, table: NativeDescriptorCall, result: Int) raises:
    """The door's `_opt_linprog` (:650-834), in its order (method, callback / x0 / integrality, options, then the
    arrays)."""
    var where = _where("linprog")
    var method = q[unsafe_offset=_I_METHOD]
    # lane w747: a float64 method (was: "the simplex method" for every word but 'pdlp')
    var simplex = method != _LP_PDLP
    # lane w747: integrality (scipy's: 0 a continuous variable, 1 an integer one), as the schema's forms write it:
    # 0 None, 1 one int for every variable (q[_I_INTEGRALITY]), 2 an array (address _A_INTEGRALITY, its count in
    # q[_I_INTEGRALITY_COUNT]). Was refused unless None or 0
    var ig_form = q[unsafe_offset=_I_INTEGRALITY_GIVEN]
    if ig_form == 1:
        _lp_integrality_value(Float64(q[unsafe_offset=_I_INTEGRALITY]), where)
    var opts = _lp_options(_options(a, q), method, where)
    # lane w747: every method word runs the algorithm it names. 'highs' is HiGHS's own choice between its solvers:
    # for a linear program HiGHS's solver='choose' takes its dual simplex method, so 'highs' runs the dual simplex
    # method here, always (a rule of the word alone: never of the problem's size, the device or a timing), and the
    # result's message says which solver ran
    var solver = _LP_DUAL if method == _LP_HIGHS else method
    var edge = q[unsafe_offset=_I_EDGE]
    if edge != 0 and solver != _LP_DUAL:
        raise Error("NotImplementedError: " + where + ": simplex_dual_edge_weight_strategy is read by the dual simplex method "
                    + "only: use method='highs-ds' or 'highs', got method '" + _lp_method_name(method) + "'")
    var batch = OptCallBatch()
    var cs = _admitted(q, 0, "c", where)
    var bc = opt_batched(cs, 1, batch, "c", where)
    var n = opt_tail(cs, 0, bc)
    var mub = 0
    var meq = 0
    var b_aub = False
    var b_bub = False
    var b_aeq = False
    var b_beq = False
    if (a[unsafe_offset=1] == 0) != (a[unsafe_offset=2] == 0):
        raise Error("ValueError: " + where + ": A_ub and b_ub must be given together")
    if (a[unsafe_offset=3] == 0) != (a[unsafe_offset=4] == 0):
        raise Error("ValueError: " + where + ": A_eq and b_eq must be given together")
    # the door admits the four (`_opt_admit_or_stub`) before their batch checks
    var aub = List[Int]()
    var bub = List[Int]()
    var aeq = List[Int]()
    var beq = List[Int]()
    if a[unsafe_offset=1] != 0:
        aub = _admitted(q, 1, "A_ub", where)
        bub = _admitted(q, 2, "b_ub", where)
    if a[unsafe_offset=3] != 0:
        aeq = _admitted(q, 3, "A_eq", where)
        beq = _admitted(q, 4, "b_eq", where)
    if a[unsafe_offset=1] != 0:
        b_aub = opt_batched(aub, 2, batch, "A_ub", where)
        b_bub = opt_batched(bub, 1, batch, "b_ub", where)
        mub = opt_tail(aub, 0, b_aub)
        opt_check_dim(opt_tail(aub, 1, b_aub), n, "A_ub's columns", where)
        opt_check_dim(opt_tail(bub, 0, b_bub), mub, "b_ub", where)
    if a[unsafe_offset=3] != 0:
        b_aeq = opt_batched(aeq, 2, batch, "A_eq", where)
        b_beq = opt_batched(beq, 1, batch, "b_eq", where)
        meq = opt_tail(aeq, 0, b_aeq)
        opt_check_dim(opt_tail(aeq, 1, b_aeq), n, "A_eq's columns", where)
        opt_check_dim(opt_tail(beq, 0, b_beq), meq, "b_eq", where)
    # lane w641 (T1 of docs/plans/SCIPY_NUMPY_ALIGNMENT_2026-12-21.md, defect 6 of part (b)): SciPy's finite check of
    # the data (scipy/optimize/_linprog_util.py:305-386 `_clean_inputs`, its words): a NaN cost never entered the
    # simplex (every compare with NaN is false), so a "solution" was answered. One parallel scan per array, once per
    # call, in SciPy's order (c, A_ub, b_ub, A_eq, b_eq)
    var lent = 0  # lane w922: bit k: array k (c, A_ub, b_ub, A_eq, b_eq) lies on the device
    for k in range(5):  # small-loop(the five arrays: one bit test each)
        lent |= _lent_bit(q, k, k)
    _lp_finite(a, 0, f5_count(cs), "c", lent & 1 != 0)
    if a[unsafe_offset=1] != 0:
        _lp_finite(a, 1, f5_count(aub), "A_ub", lent & 2 != 0)
        _lp_finite(a, 2, f5_count(bub), "b_ub", lent & 4 != 0)
    if a[unsafe_offset=3] != 0:
        _lp_finite(a, 3, f5_count(aeq), "A_eq", lent & 8 != 0)
        _lp_finite(a, 4, f5_count(beq), "b_eq", lent & 16 != 0)
    var lo = List[Float64]()
    var hi = List[Float64]()
    _lp_bounds(a, q, n, lo, hi, where)
    # lane w747: every variable's integrality (scipy broadcasts an int, or an array of one value, to c's shape)
    var integer = List[Float64](length=n, fill=Float64(0))
    var any_int = False
    if ig_form == 1:
        any_int = q[unsafe_offset=_I_INTEGRALITY] != 0
        if any_int:
            for j in range(n):  # small-loop(the variables: the one value for each)
                integer[j] = Float64(q[unsafe_offset=_I_INTEGRALITY])
    elif ig_form == 2:
        var count = q[unsafe_offset=_I_INTEGRALITY_COUNT]
        if count != n and count != 1:
            raise Error("ValueError: `integrality` must contain integers 0-3 and be broadcastable to `c.shape`.")
        var given = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=_A_INTEGRALITY])
        for j in range(n):  # small-loop(the variables' integrality, admitted once per call)
            var v = given[unsafe_offset=j if count == n else 0]
            _lp_integrality_value(v, where)
            integer[j] = v
            if v != 0.0:
                any_int = True
    _lp_semi_bounds(integer, lo, where)
    if any_int and method != _LP_HIGHS:
        raise Error("NotImplementedError: " + where + ": integer and semi-continuous variables (integrality) are "
                    + "solved with method='highs' (branch and bound over the dual simplex method), got method '"
                    + _lp_method_name(method) + "'")
    if not any_int and opts.mip_key.byte_length() > 0:
        raise Error("NotImplementedError: " + where + ": options['" + opts.mip_key + "'] is read by integer "
                    + "programs only: integrality names no integer variable")
    var is_batch = batch.size >= 0
    var B = batch.size if is_batch else 1
    if B < 1:
        raise Error("ValueError: " + where + ": the batch is empty")
    var m = mub + meq
    var ints = List[Int]()
    ints.append(n)
    ints.append(mub)
    ints.append(meq)
    ints.append(B)
    var maxiter = opts.maxiter
    if simplex and solver != _LP_IPM and not opts.limited:
        # Bland's rule takes many pivots, their count growing with the problem: a fixed 5000 stopped large ones
        # (the dual simplex method's limit grows the same way)
        maxiter = min(max(maxiter, 50 * (n + m)), 16777216)
    if edge != 0:
        maxiter += (edge - 1) * LP_EDGE_STEP  # one word for the dual simplex method's first stage (words.mojo SW_MAX_ITER)
    ints.append(maxiter)
    if not simplex:
        ints.append(opts.check)
        ints.append(opts.scaling)
    ints.append(n if bc else 0)
    ints.append(mub * n if b_aub else 0)
    ints.append(mub if b_bub else 0)
    ints.append(meq * n if b_aeq else 0)
    ints.append(meq if b_beq else 0)
    ints.append(0)
    ints.append(0)
    if any_int:
        # optimize/words.mojo WW_NODES, WW_DEPTH: the node limit, and the longest branching path a problem's
        # workspace holds (64 branchings a variable: a deeper path stops the search with status 1)
        ints.append(opts.nodes)
        ints.append(min(opts.nodes, 64 * (n + 1)))
    var floats = List[Float64]()
    if any_int:
        # SF_TOL, SF_PRIMAL, GF_REL_GAP, GF_INT_TOL (HiGHS's mip_feasibility_tolerance, 1e-6)
        floats.append(opts.tol)
        floats.append(opts.primal)
        floats.append(opts.mip_gap)
        floats.append(Float64(1e-6))
    elif solver == _LP_IPM:
        # optimize/words.mojo IF_PRIMAL, IF_DUAL, IF_GAP, IF_CROSSOVER
        floats.append(opts.primal)
        floats.append(opts.tol)
        floats.append(opts.gap)
        floats.append(Float64(1.0) if opts.crossover else Float64(0.0))
    elif simplex:
        floats.append(opts.tol)
        floats.append(opts.primal)
        if solver == _LP_PRIMAL:
            floats.append(Float64(1.0) if opts.largest else Float64(0.0))  # optimize/words.mojo SF_RULE
    else:
        floats.append(opts.eps_abs)
        floats.append(opts.eps_rel)
        floats.append(opts.step)
        floats.append(opts.suff)
        floats.append(opts.nec)
        floats.append(opts.art)
        floats.append(opts.smooth)
    # the door's `ts`: every float field float64 for the simplex method, float32 for PDLP
    var dt = MEMBER_F64 if simplex else MEMBER_F32
    var width = 2 * max(m, 1)
    var fields = List[ResultArray]()
    var made = _Answers(lent != 0)
    var x_addr = made.field(fields, "x", dt, opt_out_shape(is_batch, B, n))
    # the table's dual rows and info rows, in the method's dtype (not fields: PACK reads them). lane w641 (T1): then
    # the simplex's bounds' blocks (4 n a problem at B * 2 m: optimize/simplex_body.mojo), one flat field
    var dual_words = B * width + 4 * n * B
    var dual_shape = List[Int](length=1, fill=dual_words if lent == 0 else 1)
    var info_shape: List[Int] = [B, LI_LEN]
    var dual = f5_field("dual", dt, dual_shape, False)
    var dual_addr = f5_addr(dual)
    var info = f5_field("info", dt, info_shape, False)
    if lent != 0:
        # lane w922: the rows stay too, in words of the call's own that `_lp_pack` cuts into the fields there
        dual_addr = made.there.room(dual_words * (2 if simplex else 1))
        ints.append(lent | 1 << 7 | 1 << 8)
        _no_bound(ints)
    var stub = List[Float64](length=1, fill=0.0)
    var stub_at = Int(stub.unsafe_ptr())
    if simplex:
        # the method's own operation of the family table: the primal simplex body, the dual simplex body or the
        # interior-point body, on the column the call asked for (the device table runs each in its kernel)
        var operation = OPT_OP_SIMPLEX
        if solver == _LP_DUAL:
            operation = OPT_OP_DUAL_SIMPLEX
        elif solver == _LP_IPM:
            operation = OPT_OP_IPM
        var addresses: List[Int] = [
            a[unsafe_offset=0], a[unsafe_offset=1] if a[unsafe_offset=1] != 0 else stub_at, a[unsafe_offset=2] if a[unsafe_offset=2] != 0 else stub_at, a[unsafe_offset=3] if a[unsafe_offset=3] != 0 else stub_at,
            a[unsafe_offset=4] if a[unsafe_offset=4] != 0 else stub_at, Int(lo.unsafe_ptr()), Int(hi.unsafe_ptr()), x_addr,
            dual_addr, f5_addr(info)]
        if any_int:
            # an integer program: branch and bound over the dual simplex body (optimize/milp_body.mojo), its
            # eleventh address the variables' integrality
            operation = OPT_OP_MILP
            addresses.append(Int(integer.unsafe_ptr()))
        _ = native_descriptor_call(table, operation, addresses, ints, floats)
    else:
        # PDLP reads float32 words: the float64 C arrays narrowed once (the door casts its input to float32)
        # (lane w922: one that lies on the device is rounded there, by the same statements)
        var c32 = _Narrow(a[unsafe_offset=0], (B if bc else 1) * n, lent & 1 != 0)
        var aub32 = _Narrow(a[unsafe_offset=1], (B if b_aub else 1) * mub * n, lent & 2 != 0)
        var bub32 = _Narrow(a[unsafe_offset=2], (B if b_bub else 1) * mub, lent & 4 != 0)
        var aeq32 = _Narrow(a[unsafe_offset=3], (B if b_aeq else 1) * meq * n, lent & 8 != 0)
        var beq32 = _Narrow(a[unsafe_offset=4], (B if b_beq else 1) * meq, lent & 16 != 0)
        var lo32 = List[Float32](capacity=n)
        var hi32 = List[Float32](capacity=n)
        for j in range(n):  # small-loop(the variables: the bounds' words, the door's loop)
            lo32.append(Float32(lo[j]))
            hi32.append(Float32(hi[j]))
        _ = native_descriptor_call(table, OPT_OP_PDLP,
            [c32.at(), aub32.at(), bub32.at(), aeq32.at(), beq32.at(), Int(lo32.unsafe_ptr()), Int(hi32.unsafe_ptr()),
             x_addr, dual_addr, f5_addr(info)], ints, floats)
        c32.keep()
        aub32.keep()
        bub32.keep()
        aeq32.keep()
        beq32.keep()
        _ = len(lo32)
        _ = len(hi32)
    _ = len(lo)
    _ = len(hi)
    _ = len(stub)
    _ = len(integer)  # read through its address by the integer programs' operation: named past the call
    # scipy's mip_* fields are in the result whenever integrality is not None: 1 given with no integer variable (the
    # linear program's method ran), 2 the branch and bound ran
    var mip = 0
    if ig_form != 0:
        mip = 2 if any_int else 1
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if lent != 0:
            _lp_figures(fields, info, simplex, is_batch, B)
            if simplex:
                _lp_rows_stay[DType.uint64](made.there, fields, dual_addr, dual_words, is_batch, B, mub, meq, n)
            else:
                _lp_rows_stay[DType.float32](made.there, fields, dual_addr, dual_words, is_batch, B, mub, meq, n)
            if mip != 0:
                _lp_search(fields, info, is_batch, B, mip)
            made.there.give_into(fields)
            f5_mint(fields^, result)
            return
    _lp_pack(fields^, dual, info, simplex, is_batch, B, m, mub, meq, n, result, mip)


def _lp_rows_stay[U: DType](mut made: LentAnswers, mut fields: List[ResultArray], dual: Int, words: Int, is_batch: Bool,
                            B: Int, mub: Int, meq: Int, n: Int) raises:
    """`_lp_pack`'s cut of the dual rows (and, of the float64 methods, the bounds' blocks behind them) where they lie: one
    launch a field, then the queue's wait. A field of no element is a host field, as there."""
    comptime dt = MEMBER_F64 if U == DType.uint64 else MEMBER_F32
    var ctx = _opt_ctx()
    var rows = device_view[U](ctx, dual, words)
    var m = mub + meq
    var width = 2 * m
    var names: List[String] = ["slack", "con", "ineqlin_marginals", "eqlin_marginals"]
    var firsts: List[Int] = [m, m + mub, 0, mub]
    for part in range(4):  # small-loop(the rows' four fields)
        var count = mub if part % 2 == 0 else meq
        if count == 0:
            fields.append(f5_field(names[part].copy(), dt, opt_out_shape(is_batch, B, 0), False))
        else:
            opt_wide_row[U](made, ctx, rows, fields, names[part].copy(), firsts[part], count, width, B,
                            opt_out_shape(is_batch, B, count))
    comptime if U == DType.uint64:
        var sides: List[String] = ["lower_residual", "lower_marginals", "upper_residual", "upper_marginals"]
        var places: List[Int] = [0, 2, 1, 3]
        for part in range(4):  # small-loop(the four n-word parts of a problem's block)
            opt_wide_row[U](made, ctx, rows, fields, sides[part].copy(), B * width + places[part] * n, n, 4 * n, B,
                            opt_out_shape(is_batch, B, n))
    ctx.synchronize()
    _ = rows^


def _lp_figures(mut fields: List[ResultArray], info: ResultArray, simplex: Bool, is_batch: Bool, B: Int) raises:
    """fun, status, success, message and nit of each problem, from the info rows."""
    var one = _per_problem(is_batch, B)
    var funs = f5_field("fun", info.dtype, one, False)
    var codes = f5_field("status", MEMBER_I32, one, False)
    var nits = f5_field("nit", MEMBER_I32, one, False)
    var oks = f5_field("success", MEMBER_U8, one, True)
    var ok_at = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=f5_addr(oks))
    var texts = List[String]()
    for t in range(B):  # driver-loop: over the problems of the batch (PACK of the info rows)
        var code = opt_lp_info_row(f5_addr(info), t, simplex, f5_addr(funs), f5_addr(codes), f5_addr(nits))
        ok_at[unsafe_offset=t] = UInt8(1) if opt_lp_success(code) else UInt8(0)
        texts.append(opt_lp_message(code, opt_lp_solver_row(f5_addr(info), t, simplex)))
    _ = len(info.data)
    fields.append(funs^)
    fields.append(codes^)
    fields.append(oks^)
    fields.append(f5_text_field("message", texts, _rank(is_batch)))
    fields.append(nits^)


def _lp_search(mut fields: List[ResultArray], info: ResultArray, is_batch: Bool, B: Int, mip: Int) raises:
    """lane w747: scipy's fields of an integer program (allocated only when integrality was given)."""
    var one = _per_problem(is_batch, B)
    var counts = f5_field("mip_node_count", MEMBER_I32, one, False)
    var bounds = f5_field("mip_dual_bound", MEMBER_F64, one, False)
    var gaps = f5_field("mip_gap", MEMBER_F64, one, False)
    for t in range(B):  # driver-loop: over the problems of the batch (PACK of the search's figures)
        opt_lp_mip_row(f5_addr(info), t, mip == 2, f5_addr(counts), f5_addr(bounds), f5_addr(gaps))
    _ = len(info.data)
    fields.append(counts^)
    fields.append(bounds^)
    fields.append(gaps^)


def _lp_pack(var fields: List[ResultArray], dual: ResultArray, info: ResultArray, simplex: Bool, is_batch: Bool, B: Int,
             m: Int, mub: Int, meq: Int, n: Int, result: Int, mip: Int) raises:
    """The door's PACK of OptimizeResult (:760-821) after x, which `fields` holds: the dual rows into slack, con and the two
    marginals (the method's dtype), across the host's workers over the problems; then fun, status, success, message, nit per
    problem; with integrality given (`mip` not 0; lane w747) scipy's mip_node_count, mip_dual_bound and mip_gap."""
    var dt = info.dtype
    var slack = f5_field("slack", dt, opt_out_shape(is_batch, B, mub), False)
    var con = f5_field("con", dt, opt_out_shape(is_batch, B, meq), False)
    var m_ub = f5_field("ineqlin_marginals", dt, opt_out_shape(is_batch, B, mub), False)
    var m_eq = f5_field("eqlin_marginals", dt, opt_out_shape(is_batch, B, meq), False)
    var width = 2 * max(m, 1)
    var d_at = f5_addr(dual)
    var s_at = f5_addr(slack)
    var c_at = f5_addr(con)
    var u_at = f5_addr(m_ub)
    var e_at = f5_addr(m_eq)

    var word = 8 if simplex else 4  # the dtype's bytes
    var ub = mub * word
    var eq = meq * word

    def _rows(t: Int) {imm d_at, imm width, imm word, imm m, imm ub, imm eq, imm s_at, imm c_at, imm u_at,
                       imm e_at}:
        # PACK: one problem's rows, its own words of the four fields: the marginals, then the residuals, each the
        # inequality rows before the equality ones
        var src = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=d_at).unsafe_offset(t * width * word)
        var rest = src.unsafe_offset(m * word)
        if ub > 0:
            unsafe_memcpy(dest=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=u_at).unsafe_offset(t * ub), src=src,
                          count=ub)
            unsafe_memcpy(dest=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=s_at).unsafe_offset(t * ub), src=rest,
                          count=ub)
        if eq > 0:
            unsafe_memcpy(dest=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=e_at).unsafe_offset(t * eq), src=src.unsafe_offset(ub),
                          count=eq)
            unsafe_memcpy(dest=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=c_at).unsafe_offset(t * eq),
                          src=rest.unsafe_offset(ub), count=eq)

    if m > 0:
        host_parallelize(_rows, B, 2 * B * m)
    _ = len(dual.data)
    _lp_figures(fields, info, simplex, is_batch, B)
    fields.append(slack^)
    fields.append(con^)
    fields.append(m_ub^)
    fields.append(m_eq^)
    if simplex:
        # lane w641 (T1): scipy's lower / upper (residual, marginals) of the bounds, the body's blocks after the rows
        # (one copy of the 4 n words a problem into four fields, once per call)
        var lo_r = f5_field("lower_residual", dt, opt_out_shape(is_batch, B, n), False)
        var up_r = f5_field("upper_residual", dt, opt_out_shape(is_batch, B, n), False)
        var lo_m = f5_field("lower_marginals", dt, opt_out_shape(is_batch, B, n), False)
        var up_m = f5_field("upper_marginals", dt, opt_out_shape(is_batch, B, n), False)
        var bsrc = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=f5_addr(dual)).unsafe_offset(B * 2 * m)
        var outs: List[Int] = [f5_addr(lo_r), f5_addr(up_r), f5_addr(lo_m), f5_addr(up_m)]
        for t in range(B):  # driver-loop: over the problems of the batch (PACK of the bounds' blocks)
            for part in range(4):  # small-loop(the four n-word parts of one block)
                unsafe_memcpy(dest=MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=outs[part]).unsafe_offset(t * n),
                              src=bsrc.unsafe_offset(t * 4 * n).unsafe_offset(part * n), count=n)
        _ = len(dual.data)
        fields.append(lo_r^)
        fields.append(lo_m^)
        fields.append(up_r^)
        fields.append(up_m^)
    if mip != 0:
        _lp_search(fields, info, is_batch, B, mip)
    f5_mint(fields^, result)


# ---------------------------------------------------------------- milp (lane w747a)
# scipy.optimize.milp(c, *, integrality=None, bounds=None, constraints=None, options=None) on the body linprog's
# integrality runs (optimize/milp_body.mojo `opt_milp_problem`, the family table's operation 9: one body, two
# reference signatures, as AGENTS.md "Two references, two names, one body" has it for two functions of one library:
# SciPy itself has both `linprog(integrality=...)` and `milp`). SciPy's argument classes are VALUES here: Bounds is
# its two arrays (bounds_lower, bounds_upper; a language's pair), LinearConstraint its three (constraints_A,
# constraints_lb, constraints_ub; a language's triple): b_l <= A x <= b_u. SciPy takes one LinearConstraint or a
# sequence of them, so each of the three is an ARRAY LIST with one item a constraint (lane w747b), and the rows of
# every constraint are stacked here, in the order given, as they are copied into the body's blocks (one copy a row,
# the copy one constraint pays too). The request (the entry's descriptor): addresses 0 c, 1 constraints_A,
# 2 constraints_lb, 3 constraints_ub (each a list's table: core/function_call.mojo THE ARRAY LISTs' tables; 0: none
# given), 4 bounds_lower, 5 bounds_upper (as 0, each with its rank in int k and its extents from int 8 + 8 k),
# 6 integrality as an array (linprog's words: int 81 its form, 80 the one int, 84 the array's count), 8 / 9 the
# options dict, 11 the column's optimize table.

#: the words per item of an ARRAY LIST's table (unnamed, any_rank): address, cols, dtype, the address of the item's
#: shape block [rank, extent 0 .. 7]; word 0 of the table is the item count
comptime _LIST_WORDS = 4
comptime OPTIMIZE_FN_MILP = 14
comptime _A_MILP_A = 1
comptime _A_MILP_LB = 2
comptime _A_MILP_UB = 3
comptime _A_MILP_LOWER = 4
comptime _A_MILP_UPPER = 5


@fieldwise_init
struct _MilpItem(Copyable, Movable):
    """One item of an ARRAY LIST as the call lends it: its float64 words' address and the caller's shape."""
    var address: Int
    var shape: List[Int]


@fieldwise_init
struct _MilpRow(ImplicitlyCopyable, Movable):
    """One constraint row: its words in the caller's A, its two sides, and its places in the body's blocks (an
    equality row, an upper row, a lower row written negated; -1: none)."""
    var words: F5FloatPtr
    var lower: Float64
    var upper: Float64
    var eq: Int
    var up: Int
    var low: Int


def _milp_items(table: Int) raises -> List[_MilpItem]:
    """The items of the ARRAY LIST whose table is lent at `table`, in the caller's order; none given: no items. Once
    per list per call."""
    var items = List[_MilpItem]()
    if table == 0:
        return items^
    var words = f5_ints(table)
    for k in range(words[unsafe_offset=0]):  # small-loop(the constraints given, once per call)
        var at = 1 + _LIST_WORDS * k
        items.append(_MilpItem(words[unsafe_offset=at], f5_rank_shape(f5_ints(words[unsafe_offset=at + 3]), 0, 1)))
    return items^


def _milp_side(address: Int, have: Int, first: Int, count: Int, name: String, where: String,
               mut vals: List[Float64]) raises:
    """One side (a constraint's lb or ub, the bounds' lower or upper), `have` numbers at `address`, into the `count`
    words of `vals` from `first`: one number stands for every entry (SciPy broadcasts it), else `count` numbers; a
    NaN is refused. Once per side per call."""
    if have != 1 and have != count:
        raise Error("ValueError: " + where + ": " + name + " has " + String(have) + " values, expected 1 or "
                    + String(count))
    if count == 0:
        return
    var src = f5_floats(address)
    for j in range(count):  # small-loop(one side's numbers, admitted once per call)
        var v = src[unsafe_offset=j if have == count else 0]
        if v != v:
            raise Error("ValueError: " + where + ": " + name + " must not contain NaN")
        vals[first + j] = v


def _milp_sides(table: Int, starts: List[Int], fill: Float64, name: String, where: String) raises -> List[Float64]:
    """The constraints' b_l or b_u, one number a stacked row (`starts`: each constraint's first row, then their
    count): no list given is `fill` for every row, else one item a constraint. Once per call."""
    var given = len(starts) - 1
    var vals = List[Float64](length=starts[given], fill=fill)
    var items = _milp_items(table)
    if len(items) == 0:
        return vals^
    if len(items) != given:
        raise Error("ValueError: " + where + ": constraints gives " + String(given) + " matrices A and "
                    + String(len(items)) + " " + name + ": give one for each constraint (-inf or inf for a side that "
                    + "does not bind)")
    for k in range(given):  # small-loop(the constraints given, once per call)
        _milp_side(items[k].address, f5_count(items[k].shape), starts[k], starts[k + 1] - starts[k],
                   "constraints' " + name, where, vals)
    return vals^


def _milp(a: F5IntPtr, q: F5IntPtr, table: NativeDescriptorCall, result: Int) raises:
    """SciPy's `milp` (scipy/optimize/_milp.py `_milp_iv`, in its order: c, integrality, bounds, constraints,
    options), then ONE call of the family table's integer-program operation and the PACK of SciPy's OptimizeResult
    for milp: x, fun, status, message, success, mip_node_count, mip_dual_bound, mip_gap. Once per call: the rows
    b_l <= A x <= b_u of every constraint, in the order given, written as the body's two blocks (an equal pair one
    equality row; a finite b_u a row A x <= b_u; a finite b_l a row -A x <= -b_l), the rows copied across the host's
    workers."""
    var where = _where("milp")
    var cs = _shape(q, 0)
    if len(cs) != 1 or cs[0] < 1:
        # scipy/optimize/_milp.py:84-86, its words
        raise Error("ValueError: `c` must be a one-dimensional array of finite numbers with at least one element.")
    var n = cs[0]
    if n > OPT_MAX_WORD:
        raise Error("ValueError: " + where + ": c has " + String(n) + " variables, more than a call holds")
    var lent = _lent_bit(q, 0, 0)  # lane w922: c on the device (the rows of A are sorted here, by their sides' numbers)
    if not _finite64(a[unsafe_offset=0], n, lent != 0):
        raise Error("ValueError: `c` must be a one-dimensional array of finite numbers with at least one element.")
    # integrality: linprog's forms and words
    var integer = List[Float64](length=n, fill=Float64(0))
    var ig_form = q[unsafe_offset=_I_INTEGRALITY_GIVEN]
    if ig_form == 1:
        _lp_integrality_value(Float64(q[unsafe_offset=_I_INTEGRALITY]), where)
        for j in range(n):  # small-loop(the variables: the one value for each)
            integer[j] = Float64(q[unsafe_offset=_I_INTEGRALITY])
    elif ig_form == 2:
        var count = q[unsafe_offset=_I_INTEGRALITY_COUNT]
        if count != n and count != 1:
            raise Error("ValueError: `integrality` must contain integers 0-3 and be broadcastable to `c.shape`.")
        var given = f5_floats(a[unsafe_offset=_A_INTEGRALITY])
        for j in range(n):  # small-loop(the variables' integrality, admitted once per call)
            var v = given[unsafe_offset=j if count == n else 0]
            _lp_integrality_value(v, where)
            integer[j] = v
    # bounds: SciPy's default Bounds(0, inf)
    var lo = List[Float64](length=n, fill=Float64(0))
    if a[unsafe_offset=_A_MILP_LOWER] != 0:
        _milp_side(a[unsafe_offset=_A_MILP_LOWER], f5_count(_shape(q, _A_MILP_LOWER)), 0, n, "bounds.lb", where, lo)
    var hi = List[Float64](length=n, fill=_inf64())
    if a[unsafe_offset=_A_MILP_UPPER] != 0:
        _milp_side(a[unsafe_offset=_A_MILP_UPPER], f5_count(_shape(q, _A_MILP_UPPER)), 0, n, "bounds.ub", where, hi)
    for j in range(n):  # small-loop(the variables, admitted once per call)
        if not (lo[j] <= hi[j]) or lo[j] == _inf64() or hi[j] == -_inf64():
            raise Error("ValueError: " + where + ": invalid bounds for variable " + String(j) + ": ("
                        + String(lo[j]) + ", " + String(hi[j]) + ")")
    _lp_semi_bounds(integer, lo, where)
    # constraints: b_l <= A x <= b_u, one or several (SciPy's sequence of LinearConstraints), their rows stacked:
    # starts[k] is constraint k's first row, starts[last] the count of all rows
    var parts = _milp_items(a[unsafe_offset=_A_MILP_A])
    if len(parts) == 0 and (a[unsafe_offset=_A_MILP_LB] != 0 or a[unsafe_offset=_A_MILP_UB] != 0):
        raise Error("ValueError: " + where + ": constraints gives b_l or b_u without A")
    var m = 0
    var starts = List[Int](capacity=len(parts) + 1)
    for k in range(len(parts)):  # small-loop(the constraints given, once per call)
        ref shape = parts[k].shape
        var count = 1
        if len(shape) == 1:
            opt_check_dim(shape[0], n, "constraints' A (one row)", where)
        elif len(shape) == 2 and shape[1] == n:
            count = shape[0]
        else:
            # scipy/optimize/_milp.py:134, its words
            raise Error("ValueError: The shape of `A` must be (len(b_l), len(c)).")
        starts.append(m)
        m += count
        if m > OPT_MAX_WORD:
            raise Error("ValueError: " + where + ": constraints has " + String(m) + " rows, more than a call holds")
        if count > 0 and not host_all_finite_f64(f5_floats(parts[k].address), count * n):
            raise Error("ValueError: " + where + ": constraints' A must not contain inf or nan")
    starts.append(m)
    var bl = _milp_sides(a[unsafe_offset=_A_MILP_LB], starts, -_inf64(), "b_l", where)
    var bu = _milp_sides(a[unsafe_offset=_A_MILP_UB], starts, _inf64(), "b_u", where)
    # each stacked row's words, sides and places in the body's blocks
    var places = List[_MilpRow](capacity=m)
    var mub = 0
    var meq = 0
    for k in range(len(parts)):  # small-loop(the constraints given, once per call)
        # (the rows' places are a prefix count: serial by nature)
        for i in range(starts[k], starts[k + 1]):  # driver-loop: over the constraint rows
            var place = _MilpRow(f5_floats(parts[k].address).unsafe_offset((i - starts[k]) * n), bl[i], bu[i], -1, -1, -1)
            if bl[i] == bu[i]:
                if bl[i] == _inf64() or bl[i] == -_inf64():
                    raise Error("ValueError: " + where + ": constraint row " + String(i) + " has b_l = b_u = "
                                + String(bl[i]))
                place.eq = meq
                meq += 1
            else:
                if bu[i] != _inf64():
                    place.up = mub
                    mub += 1
                if bl[i] != -_inf64():
                    place.low = mub
                    mub += 1
            places.append(place)
    var aub = List[Float64](length=max(mub * n, 1), fill=Float64(0))
    var bub = List[Float64](length=max(mub, 1), fill=Float64(0))
    var aeq = List[Float64](length=max(meq * n, 1), fill=Float64(0))
    var beq = List[Float64](length=max(meq, 1), fill=Float64(0))
    if m > 0:
        # one task a stacked row: it writes that row's places only. The lists are captured as they are, so they live
        # through the split; a whole row goes by unsafe_memcpy from the lists' own pointers (an element loop through a
        # span would test every index)
        def _row(i: Int) {imm places, mut aub, mut bub, mut aeq, mut beq, imm n}:
            var place = places[i]
            if place.eq >= 0:
                unsafe_memcpy(dest=aeq.unsafe_ptr().unsafe_offset(place.eq * n), src=place.words, count=n)
                beq[place.eq] = place.upper
            if place.up >= 0:
                unsafe_memcpy(dest=aub.unsafe_ptr().unsafe_offset(place.up * n), src=place.words, count=n)
                bub[place.up] = place.upper
            if place.low >= 0:
                var dst = aub.unsafe_ptr().unsafe_offset(place.low * n)
                for j in range(n):  # C-form copy: one row negated (a row A x >= b_l as -A x <= -b_l)
                    dst[unsafe_offset=j] = -place.words[unsafe_offset=j]
                bub[place.low] = -place.lower

        host_parallelize(_row, m, m * n)
    # options (scipy/optimize/_milp.py:140: disp, presolve, time_limit, node_limit, mip_rel_gap)
    var v = _options(a, q)
    var nodes = 1000000
    var rel_gap = Float64(1e-4)
    if v.given:
        var seen = 0
        var k = v.find("disp", seen)
        if k >= 0 and v.values[k] == v.values[k] and v.values[k] != 0.0:
            raise Error("NotImplementedError: " + where + ": options['disp']=True is not available")
        _ = v.find("presolve", seen)  # either value: a presolve never changes the optimum; the problem is solved as given
        k = v.find("time_limit", seen)
        if k >= 0 and v.values[k] == v.values[k] and v.values[k] != _inf64():
            raise Error("NotImplementedError: " + where + ": options['time_limit'] is not available: where a clock "
                        + "stops a search differs from machine to machine; options['node_limit'] limits it the same "
                        + "way on every one")
        k = v.find("node_limit", seen)
        if k >= 0 and v.values[k] == v.values[k]:
            nodes = _opt_int(v.values[k], "options['node_limit']", where)
        k = v.find("mip_rel_gap", seen)
        if k >= 0 and v.values[k] == v.values[k]:
            rel_gap = v.values[k]
        if seen != len(v.keys):
            raise Error("ValueError: " + where + ": unknown key in options " + v.keys_text()
                        + ": milp takes disp, presolve, time_limit, node_limit and mip_rel_gap")
    if nodes < 1 or nodes > 16777216:
        raise Error("ValueError: " + where + ": options['node_limit'] must be in [1, 16777216], got " + String(nodes))
    opt_nonneg(rel_gap, "options['mip_rel_gap']", where)
    # the table's words (optimize/words.mojo SW_*, WW_NODES, WW_DEPTH; SF_TOL, SF_PRIMAL, GF_REL_GAP, GF_INT_TOL):
    # linprog's own for an integer program (HiGHS's 1e-7 feasibility tolerances are linprog's 1e-9 here, the simplex
    # methods' defaults; mip_feasibility_tolerance 1e-6)
    var rows = mub + meq
    var ints: List[Int] = [n, mub, meq, 1, min(max(5000, 50 * (n + rows)), 16777216), 0, 0, 0, 0, 0, 0, 0, nodes,
                           min(nodes, 64 * (n + 1))]
    var floats: List[Float64] = [Float64(1e-9), Float64(1e-9), rel_gap, Float64(1e-6)]
    var fields = List[ResultArray]()
    var made = _Answers(lent != 0)
    var x_addr = made.field(fields, "x", MEMBER_F64, List[Int](length=1, fill=n))
    if lent != 0:
        ints.append(lent | 1 << 7)
        _no_bound(ints)
    var dual_shape: List[Int] = [2 * max(rows, 1) + 4 * n]
    var info_shape: List[Int] = [1, LI_LEN]
    var dual = f5_field("dual", MEMBER_F64, dual_shape, False)
    var info = f5_field("info", MEMBER_F64, info_shape, False)
    var addresses: List[Int] = [
        a[unsafe_offset=0], Int(aub.unsafe_ptr()), Int(bub.unsafe_ptr()), Int(aeq.unsafe_ptr()), Int(beq.unsafe_ptr()),
        Int(lo.unsafe_ptr()), Int(hi.unsafe_ptr()), x_addr, f5_addr(dual), f5_addr(info), Int(integer.unsafe_ptr())]
    _ = native_descriptor_call(table, OPT_OP_MILP, addresses, ints, floats)
    # every list read through its address by the call: named past it
    _ = len(aub)
    _ = len(bub)
    _ = len(aeq)
    _ = len(beq)
    _ = len(lo)
    _ = len(hi)
    _ = len(integer)
    _ = len(dual.data)
    var one = List[Int]()
    var funs = f5_field("fun", MEMBER_F64, one, False)
    var codes = f5_field("status", MEMBER_I32, one, False)
    var nits = f5_field("nit", MEMBER_I32, one, False)
    var oks = f5_field("success", MEMBER_U8, one, True)
    var counts = f5_field("mip_node_count", MEMBER_I32, one, False)
    var bounds = f5_field("mip_dual_bound", MEMBER_F64, one, False)
    var gaps = f5_field("mip_gap", MEMBER_F64, one, False)
    var code = opt_lp_info_row(f5_addr(info), 0, True, f5_addr(funs), f5_addr(codes), f5_addr(nits))
    if opt_lp_success(code):
        oks.data[0] = UInt8(1)  # the field was minted zeroed
    var texts = List[String]()
    texts.append(opt_lp_message(code, opt_lp_solver_row(f5_addr(info), 0, True)))
    opt_lp_mip_row(f5_addr(info), 0, True, f5_addr(counts), f5_addr(bounds), f5_addr(gaps))
    _ = len(info.data)
    _ = len(nits.data)  # SciPy's milp result has no nit: the pivots are not a field of it
    fields.append(funs^)
    fields.append(codes^)
    fields.append(oks^)
    fields.append(f5_text_field("message", texts, 0))
    fields.append(counts^)
    fields.append(bounds^)
    fields.append(gaps^)
    made.there.give_into(fields)
    f5_mint(fields^, result)


# ---------------------------------------------------------------- minimize


struct _MinOptions(Movable):
    var maxiter: Int
    var maxfev: Int
    var maxcor: Int
    var maxls: Int
    var gtol: Float64
    var ftol: Float64
    var xatol: Float64
    var fatol: Float64
    var adaptive: Int  # lane w641a: Nelder-Mead's options['adaptive'] (the MW_ADAPTIVE word)
    var trace: Bool    # Nelder-Mead's options['return_all']

    def __init__(out self, lbfgs: Bool, n: Int):
        """The door's `MinOptions` defaults."""
        self.maxiter = 15000 if lbfgs else 200 * n
        self.maxfev = 15000 if lbfgs else 200 * n
        self.maxcor = 10
        self.maxls = 20
        self.gtol = Float64(1e-5)
        self.ftol = Float64(2.220446049250313e-09)
        self.xatol = Float64(1e-4)
        self.fatol = Float64(1e-4)
        self.adaptive = 0
        self.trace = False


def _min_options(v: _Options, lbfgs: Bool, slsqp: Bool, n: Int, tol_given: Bool, tol: Float64, where: String,
                 mut notices: List[String]) raises -> _MinOptions:
    """The door's `_min_options` (:883-952) over the lent dict and `tol`. lane w641 (T1 of
    docs/plans/SCIPY_NUMPY_ALIGNMENT_2026-12-21.md): each method takes SciPy's keys (L-BFGS-B: maxcor, maxls, ftol,
    gtol, maxfun (enforced: the evaluations' limit), eps, finite_diff_rel_step, workers; SLSQP: ftol, eps,
    finite_diff_rel_step, workers; Nelder-Mead: maxfev, xatol, fatol, adaptive, initial_simplex, bounds); eps,
    finite_diff_rel_step and workers set SciPy's finite-difference gradient, and every objective here has its analytic
    gradient (SciPy too takes no finite difference when jac is given), so they change nothing; any other key is SciPy's
    OptimizeWarning notice "Unknown solver options: ..." (was a ValueError) appended to `notices`."""
    var o = _MinOptions(lbfgs, n)
    if tol_given:
        opt_nonneg(tol, "tol", where)
        if lbfgs:
            o.ftol = tol
            o.gtol = tol
        else:
            o.xatol = tol
            o.fatol = tol
    if not v.given:
        return o^
    var seen = 0
    var k = v.find("maxiter", seen)
    if k >= 0:
        o.maxiter = _opt_int(v.values[k], "options['maxiter']", where)
    var known = List[String]()
    known.append("maxiter")
    if slsqp or not lbfgs:
        # lane w641a: SciPy's SLSQP and Nelder-Mead take disp (it prints their convergence messages); SciPy 1.18's
        # L-BFGS-B has no disp (scipy/optimize/_lbfgsb_py.py:272-275), so there it is an unknown option's notice
        k = v.find("disp", seen)
        if k >= 0 and v.values[k] != 0.0:
            raise Error("NotImplementedError: " + where + ": options['disp']=True is not available (nothing is "
                        + "printed: read the result's message, status and nit)")
        known.append("disp")
    if lbfgs:
        # SciPy's keys of both gradient methods: the finite-difference settings (no effect: analytic gradients)
        _ = v.find("eps", seen)
        _ = v.find("finite_diff_rel_step", seen)
        _ = v.find("workers", seen)
        k = v.find("ftol", seen)
        if k >= 0:
            o.ftol = v.values[k]
        known.append("eps")
        known.append("finite_diff_rel_step")
        known.append("workers")
        known.append("ftol")
    if lbfgs and not slsqp:
        k = v.find("maxcor", seen)
        if k >= 0:
            o.maxcor = _opt_int(v.values[k], "options['maxcor']", where)
        k = v.find("maxls", seen)
        if k >= 0:
            o.maxls = _opt_int(v.values[k], "options['maxls']", where)
        k = v.find("gtol", seen)
        if k >= 0:
            o.gtol = v.values[k]
        k = v.find("maxfun", seen)
        if k >= 0:
            o.maxfev = _opt_int(v.values[k], "options['maxfun']", where)
        known.append("maxcor")
        known.append("maxls")
        known.append("gtol")
        known.append("maxfun")
    elif not lbfgs:
        k = v.find("maxfev", seen)
        if k >= 0:
            o.maxfev = _opt_int(v.values[k], "options['maxfev']", where)
        k = v.find("xatol", seen)
        if k >= 0:
            o.xatol = v.values[k]
        k = v.find("fatol", seen)
        if k >= 0:
            o.fatol = v.values[k]
        k = v.find("adaptive", seen)
        if k >= 0 and v.values[k] != 0.0:
            o.adaptive = 1  # lane w641a: scipy's dimension-adapted coefficients (optimize/min_body.mojo)
        k = v.find("return_all", seen)
        if k >= 0 and v.values[k] != 0.0:
            o.trace = True  # the result's allvecs (optimize/iterates_run.mojo)
        k = v.find("initial_simplex", seen)
        if k >= 0:
            raise Error("TypeError: " + where + ": options holds numbers: give initial_simplex, an array, as minimize's "
                        + "own argument")
        k = v.find("bounds", seen)
        if k >= 0:
            # SciPy's minimize passes its bounds argument to Nelder-Mead as this keyword, so the option is a TypeError
            # there (two values for one keyword)
            raise Error("TypeError: " + where + ": options['bounds'] is minimize's bounds argument: pass the bounds "
                        + "there")
        known.append("maxfev")
        known.append("xatol")
        known.append("fatol")
        known.append("adaptive")
        known.append("return_all")
    if seen != len(v.keys):
        notices.append(_min_unknown(v, known))
    if o.maxiter < 0 or o.maxiter > 16777216 or o.maxfev < 1 or o.maxfev > 16777216:
        raise Error("ValueError: " + where + ": maxiter and maxfev must be in [0, 16777216] (maxfev at least 1)")
    if o.maxcor < 1 or o.maxcor > 100:
        raise Error("ValueError: " + where + ": options['maxcor'] must be in [1, 100]")
    if o.maxls < 1 or o.maxls > 100:
        raise Error("ValueError: " + where + ": options['maxls'] must be in [1, 100]")
    opt_nonneg(o.gtol, "options['gtol']", where)
    opt_nonneg(o.ftol, "options['ftol']", where)
    opt_nonneg(o.xatol, "options['xatol']", where)
    opt_nonneg(o.fatol, "options['fatol']", where)
    return o^


struct _LinearHeld(Movable):
    """keep_feasible of minimize's linear rows (lane w838: a LinearConstraint's). `rows`: 1 for each inequality that is held,
    0 for the others, in the block's order (empty: none is). `asked`: it was given, an equality's included."""

    var rows: List[Float32]
    var asked: Bool

    def __init__(out self):
        self.rows = List[Float32]()
        self.asked = False


def _sparse_rows(q: F5IntPtr) -> Bool:
    """Whether minimize's constraints are one sparse matrix (core/sparse_admit.mojo's descriptor)."""
    return (q[unsafe_offset=_I_ROWS_DTYPE] & SPARSE_LAYOUT_BIT) != 0


def _factor_of(asked: Int, sparse: Bool, rows_sparse: Bool) raises -> Int:
    """trust-constr's factor (words.mojo TF_*) by factorization_method's code `asked` (0 None, 1 'QRFactorization', 2
    'SVDFactorization', 3 'NormalEquation', 4 'AugmentedSystem') and the kind of the constraints' matrix, `sparse`: scipy's
    rule and words (_trustregion_constr/projections.py `projections`). None is the library's own choice: Cholesky's factor of
    A A', the cheapest a step, and scipy's augmented system for rows given as a sparse matrix (`rows_sparse`)."""
    if asked == 0:
        return TF_AUGMENTED if rows_sparse else TF_NORMAL
    if sparse:
        if asked == 1 or asked == 2:
            raise Error("ValueError: Method not allowed for sparse array.")
        return TF_NORMAL if asked == 3 else TF_AUGMENTED
    if asked == 3 or asked == 4:
        raise Error("ValueError: Method not allowed for dense array.")
    return TF_SVD if asked == 2 else TF_QR


def _factor_kind(q: F5IntPtr, given: _Options, ruled: Bool, linear: Bool, where: String) raises -> Int:
    """`_factor_of` by the kind of the constraints' matrices: the kind they are given in, one for all, or (lane w1091) the
    one options['sparse_jacobian'] turns every one of them into. `ruled`: some constraint is a program; `linear`: rows are
    given."""
    var asked = q[unsafe_offset=_I_FACTOR]
    var rows_sparse = _sparse_rows(q)
    var sparse = rows_sparse or not (ruled or linear)
    var unread = 0
    var k = given.find("sparse_jacobian", unread) if given.given else -1
    if k >= 0:
        sparse = given.values[k] != 0.0
        rows_sparse = sparse and linear and not ruled
    elif ruled and rows_sparse:
        raise Error("ValueError: All constraints must have the same kind of the Jacobian --- either all sparse or all dense. "
                    + "You can set the sparsity globally by setting `sparse_jacobian` to either True of False.")
    var factor = _factor_of(asked, sparse, rows_sparse)
    if factor == TF_AUGMENTED and ruled:
        raise Error("NotImplementedError: " + where + ": factorization_method='AugmentedSystem' takes rows whose places do not "
                    + "change, and a constraint that is a program has others at each point: use 'NormalEquation'")
    return factor


def _sqp_block(a: F5IntPtr, q: F5IntPtr, n: Int, where: String, mut meq: Int, mut mineq: Int,
               mut held: _LinearHeld) raises -> List[Float32]:
    """The door's `_sqp_block` (:955-1049) over the C form: constraints (k, n + 2) rows [type | A | b] (type 0 'eq',
    1 'ineq'; with keep_feasible -1 and 2, words.mojo ROW_*, which `held` tells; one row may be given as a vector (n + 2,); a
    sparse matrix of the rows is written out here, once), bounds (n, 2) as given (a None side is the door's -1e30 / +1e30 fill). Rows [a | b] of the equalities, then of the
    inequalities, then lb, then ub."""
    # care-functions (2026-12-06): ONE block of its exact size, each constraint row copied once to its place (the
    # lane's body appended element by element into two growing lists, the kind tested per element, then copied the
    # inequalities and both bound lists onto the equalities: three regrowths and a second copy of every word)
    meq = 0
    mineq = 0
    var rows = 0
    var cols = 0
    var src = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=3])
    var made = List[Float32]()  # the rows of a sparse matrix
    if a[unsafe_offset=3] != 0:
        var cs = _shape(q, 3)
        rows = cs[0] if len(cs) == 2 else 1
        cols = cs[len(cs) - 1] if len(cs) >= 1 else 0
        if (len(cs) != 1 and len(cs) != 2) or cols != n + 2:
            raise Error("ValueError: " + where + ": constraints are given to the C library as a (k, " + String(n + 2)
                        + ") array: each row its type (0 'eq', 1 'ineq'), A's row (" + String(n) + ",) and b")
        if _sparse_rows(q) and rows > 0:
            src = f5_singles(sparse_densify(sparse_desc_read(a[unsafe_offset=3], rows, cols, where), where, made).data)
        for r in range(rows):  # admission: the caller's constraint rows (their type words, in the door's order)
            var kind = src[unsafe_offset=r * cols]
            if kind == ROW_EQUAL:
                meq += 1
            elif kind == ROW_LEAST:
                mineq += 1
            elif kind == ROW_LEAST_HELD:
                mineq += 1
                held.asked = True
                held.rows.resize(mineq, Float32(0))
                held.rows[mineq - 1] = Float32(1)
            elif kind == ROW_EQUAL_ASKED:
                meq += 1
                held.asked = True
            else:
                raise Error("ValueError: " + where + ": constraint type must be 'eq' or 'ineq' (0 or 1 in the C "
                            + "form's first column; with keep_feasible -1 or 2), got " + String(kind))
        if len(held.rows) > 0:
            held.rows.resize(mineq, Float32(0))
    var total = (meq + mineq) * (n + 1) + 2 * n
    var block = List[Float32](unsafe_uninit_length=total)  # every word is written below
    var dst = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(block.unsafe_ptr()))
    var eq_at = 0
    var ineq_at = meq * (n + 1)
    for r in range(rows):  # admission: the caller's constraint rows, one row copy each
        if src[unsafe_offset=r * cols] <= ROW_EQUAL:  # (an equality's words are 0 and -1)
            unsafe_memcpy(dest=dst.unsafe_offset(eq_at), src=src.unsafe_offset(r * cols).unsafe_offset(1), count=n + 1)
            eq_at += n + 1
        else:
            unsafe_memcpy(dest=dst.unsafe_offset(ineq_at), src=src.unsafe_offset(r * cols).unsafe_offset(1), count=n + 1)
            ineq_at += n + 1
    _ = len(made)  # read through `src` above
    _fill_bounds(a, q, n, dst.unsafe_offset((meq + mineq) * (n + 1)))
    return block^


def _fill_bounds(a: F5IntPtr, q: F5IntPtr, n: Int, dst: MutPointer[Float32, MutUntrackedOrigin]) raises:
    """lb (n words) then ub (n words) at `dst`: the caller's (n, 2) (lo, hi) pairs, or the door's -1e30 / +1e30 fill
    (an infinity, a NaN, or a value of magnitude 1e30 or more is an unbounded side in the body). lane w641 (T1): SciPy's
    words (scipy/optimize/_minimize.py:1108-1118 `standardize_bounds` / `_validate_bounds`) for a bounds count other
    than x0's length and for an upper bound below its lower one (were the library's own). Once per call."""
    var lb = dst
    var ub = dst.unsafe_offset(n)
    for j in range(n):  # admission: the variables' default bounds (the door's -1e30 / +1e30 fill)
        lb[unsafe_offset=j] = Float32(-1.0e30)
        ub[unsafe_offset=j] = Float32(1.0e30)
    if a[unsafe_offset=4] != 0:
        var bs = _shape(q, 4)
        # (lane w835: a third column is Bounds' keep_feasible, which trust-constr alone reads: `_strict_bounds`)
        var cols = bs[1] if len(bs) == 2 else 0
        if (cols != 2 and cols != 3) or bs[0] != n:
            raise Error("ValueError: The number of bounds is not compatible with the length of `x0`.")
        var bsrc = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=4])
        for j in range(n):  # admission: over the variables' bounds
            lb[unsafe_offset=j] = bsrc[unsafe_offset=cols * j]
            ub[unsafe_offset=j] = bsrc[unsafe_offset=cols * j + 1]
            if ub[unsafe_offset=j] < lb[unsafe_offset=j]:
                raise Error("ValueError: An upper bound is less than the corresponding lower bound.")


def _simplex_block(a: F5IntPtr, q: F5IntPtr, n: Int, bounded: Bool, bounds: List[Float32],
                   where: String) raises -> List[Float32]:
    """Nelder-Mead's block with the caller's first simplex (lane w795: scipy's initial_simplex, in its refusals' words):
    the n + 1 vertices where a constraint row stands for SLSQP, n words and a spare one each, then the bounds (`bounds`,
    lb then ub, when `bounded`). Shared by every problem of a batch, as Powell's direc is. Once per call."""
    var rows = q[unsafe_offset=_I_SIMPLEX_ROWS]
    var cols = q[unsafe_offset=_I_SIMPLEX_COLS]
    if rows != cols + 1:
        raise Error("ValueError: `initial_simplex` should be an array of shape (N+1,N)")
    if cols != n:
        raise Error("ValueError: Size of `initial_simplex` is not consistent with `x0`")
    var src = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=_A_SIMPLEX])
    var block = List[Float32](length=rows * (n + 1) + 2 * n, fill=Float32(0))
    for k in range(rows):  # admission: the vertices
        for j in range(n):  # admission: one vertex
            if not (src[unsafe_offset=k * n + j] > -_inf32() and src[unsafe_offset=k * n + j] < _inf32()):
                raise Error("ValueError: " + where + ": initial_simplex must hold finite numbers")
            block[k * (n + 1) + j] = src[unsafe_offset=k * n + j]
    for j in range(2 * n):  # admission: the bounds, or no bound on either side
        block[rows * (n + 1) + j] = bounds[j] if bounded else (Float32(-1.0e30) if j < n else Float32(1.0e30))
    return block^


def _tnc_words(address: Int, count: Int, n: Int, at: Int, name: String, where: String,
               mut block: List[Float32]) raises:
    """TNC's scale or offset (n words, or absent: the block keeps its NaN marks) into the block at `at`."""
    if address == 0:
        return
    if count != n:
        raise Error("ValueError: " + where + ": " + name + " holds " + String(count) + " numbers for the " + String(n)
                    + " variables of x0")
    var src = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=address)
    for j in range(n):  # admission: the variables' words
        block[at + j] = src[unsafe_offset=j]


def _held_rows(n: Int, block: List[Float32], meq: Int, held: _LinearHeld) -> List[Float32]:
    """The linear inequalities a x >= b that `held` marks, rows [a | b] of `block` after its meq equalities: what SLSQP asks of a
    start before it solves (optimize/rules_fn_run.mojo `starts_broken`); trust-constr's own body asks. Empty: none is held."""
    var rows = List[Float32]()
    for i in range(len(held.rows)):  # admission: the linear inequalities, with keep_feasible only
        if held.rows[i] != Float32(0):
            for j in range(n + 1):  # admission: one row
                rows.append(block[(meq + i) * (n + 1) + j])
    return rows^


def _user_args(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, lent: Int, mut parts: LentParts) raises -> List[Float32]:
    """What minimize's args hold for an objective that is a program: args_0, args_1 and args_2 one behind another; an inner
    request's are packed as every other function's. An array on the device (bit k of `lent`) keeps its place there, in
    `parts`: the run writes its words over the plan's (words.mojo OW_BOUND)."""
    if f[unsafe_offset=_F_INNER] != 0.0:
        return opt_args_behind(a, q, f, I_ARGS, parts)
    var args = List[Float32]()
    for k in range(1, 3):  # small-loop(the tuple's two arrays)
        if a[unsafe_offset=k] == 0:
            continue
        if (lent >> k) & 1 != 0:
            # lane w996: it leaves no word on the host: `parts.room` counts its words, the binding's `behind`
            # (optimize/fn_shared.mojo `opt_with_args`)
            _ = parts.behind(args, a[unsafe_offset=k], f5_count(_shape(q, k)))
        else:
            args.extend(f5_lent[DType.float32](a[unsafe_offset=k], f5_count(_shape(q, k))))
    if q[unsafe_offset=_I_ALPHA_GIVEN] != 0:
        args.append(Float32(f[unsafe_offset=_F_ALPHA]))
    return args^


def _args_home(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, lent: Int) raises -> List[Float32]:
    """`_user_args` with every number on the host (lane w1354: hessp's program is bound there); an inner request's are fmin_ncg's."""
    if f[unsafe_offset=_F_INNER] != 0.0:
        return opt_args(a, q, f, I_ARGS)
    var args = List[Float32]()
    for k in range(1, 3):  # small-loop(the tuple's two arrays)
        if a[unsafe_offset=k] != 0:
            var count = f5_count(_shape(q, k))
            args.extend(lent_home(a[unsafe_offset=k], count) if (lent >> k) & 1 != 0 else f5_lent[DType.float32](a[unsafe_offset=k], count))
    if q[unsafe_offset=_I_ALPHA_GIVEN] != 0:
        args.append(Float32(f[unsafe_offset=_F_ALPHA]))
    return args^


def _hessp_admitted(method: Int, f: F5FloatPtr, named: Int, where: String) raises:
    """What a hessp is refused for before the solve is read (lane w1354)."""
    if method != MIN_NEWTON_CG and method != MIN_TRUST_NCG and method != MIN_TRUST_KRYLOV and method != MIN_TRUST_CONSTR:
        raise Error("ValueError: " + where + ": hessp is read by 'Newton-CG', 'trust-ncg', 'trust-krylov' and 'trust-constr': the other methods use "
                    + "no product of the Hessian with a vector ('dogleg' and 'trust-exact' form the whole Hessian)")
    if f[unsafe_offset=_F_HESS] != 0.0:
        raise Error("ValueError: " + where + ": give hess or hessp, one of them")
    if named >= 0:
        raise Error("ValueError: " + where + ": hessp needs the objective as a mojolearn.optimize.UserObjective too: a built-in objective has its own "
                    + "exact products")


def _hess_admitted(method: Int, a: F5IntPtr, products: Int, named: Int, where: String) raises:
    """What a hess that is a program is refused for before the solve is read (lane w1432)."""
    if method != MIN_NEWTON_CG and (method < MIN_DOGLEG or method > MIN_TRUST_CONSTR):
        raise Error("ValueError: " + where + ": hess as a program is read by 'Newton-CG', 'dogleg', 'trust-ncg', 'trust-krylov', 'trust-exact' and "
                    + "'trust-constr': the other methods use no Hessian")
    if products != 0 or a[unsafe_offset=_A_STRATEGY] != 0:
        raise Error("ValueError: " + where + ": give hess, hessp or hess_strategy, one of them")
    if named >= 0:
        raise Error("ValueError: " + where + ": hess as a program needs the objective as a mojolearn.optimize.UserObjective too: a built-in "
                    + "objective has its own exact Hessian")


def _hess_plan(matrix: Int, args: List[Float32], n: Int, whole: Bool, name: String, where: String) raises -> List[Float32]:
    """The plan of hess's program, a program of x, args bound (lane w1432): the matrix itself (`whole`), or its product with a vector."""
    var record = opt_objective_record(matrix, where, name + " must be a mojolearn.optimize.UserObjective over a saved mojolearn.ops program")
    return opt_with_args(hessian_lowered(record, n, len(args), whole, name, where), args, where + ": " + name)


def _hessp_plan(products: Int, args: List[Float32], n: Int, where: String) raises -> List[Float32]:
    """The plan of hessp's program, a program of (x, p), args bound (lane w1354)."""
    var plan = opt_with_args(_objective_plan(products, where, "hessp must be a mojolearn.optimize.UserObjective over a saved mojolearn.ops program"),
                             args, where + ": hessp")
    if um_plan_header(plan, UH_D) != 2 * n or um_plan_header(plan, uh_in_size(0)) != n or um_plan_header(plan, UH_OUTN) != n:
        raise Error("ValueError: " + where + ": the program of hessp takes x and p, " + String(n) + " numbers each, then args, and answers the "
                    + String(n) + " of the Hessian's product with p")
    return plan^


def _rule_args(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr) raises -> List[Float32]:
    """The constraint program's own args: fmin_cobyla's consargs, in its inner request alone."""
    if f[unsafe_offset=_F_INNER] == 0.0:
        return List[Float32]()
    return opt_args(a, q, f, I_RULE_ARGS, A_RULE_ARGS, F_RULE_ARGS)


def _user_plan(a: F5IntPtr, q: F5IntPtr, program: Int, where: String, wrong: String) raises -> List[Float32]:
    """A UserObjective's plan (the door's `optimize_usermodel_buf` -> `usermodel_plan`): a UserObjective state's
    (`_objective_plan`), or its record (int_words, float_words, parameters) from the three arrays."""
    if program != 0:
        return _objective_plan(program, where, wrong)
    var ni = q[unsafe_offset=5]  # (lane w922: the three vectors' lengths, where their ranks and extents were: ints 48 to 62 are free)
    var nf = q[unsafe_offset=6]
    var np = q[unsafe_offset=7]
    var xi = List[Int64](capacity=ni)
    var xf = List[Float32](capacity=nf)
    var params = List[Float32](capacity=np)
    var pi = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=5])
    var pf = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=6])
    var pp = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=7])
    for k in range(ni):  # admission: the record's words (UNPACK copies them as the door's `_words_i64`)
        xi.append(pi[unsafe_offset=k])
    for k in range(nf):  # admission: the record's float words
        xf.append(pf[unsafe_offset=k])
    for k in range(np):  # admission: the record's parameters
        params.append(pp[unsafe_offset=k])
    return um_lower_record(xi, xf, params, where + ": the program record")


def _asked_linear(mut p: RuledProblem, block: List[Float32], mut asked: AskedObjective, x0: Int, x0_lent: Bool, batched: Bool,
                  count: Int, x_addr: Int, g_addr: Int, there: Bool, mut info: List[Float32], where: String) raises:
    """minimize(method='SLSQP') with linear rows and bounds alone, of an objective whose program calls the library (lane
    w1254): `count` starts (`batched`: one each, else x0 for all), the rows and bounds of `block`; x and jac at their
    addresses (`there`: device words), the info rows in `info`, as the table's operation leaves them."""
    var n = p.n
    var rows = (p.meq + p.mineq) * (n + 1)
    for k in range(rows):  # admission: the linear rows
        p.linear.append(block[k])
    for k in range(2 * n):  # admission: the bounds
        p.bounds[k] = block[rows + k]
    # (lane w1318: a start on the device is read there, where the solve's block has its place: it came home and went up. x0 is
    # the one array that makes a batch of an objective that is a program, so a start for all is a start for one)
    var starts = List[Float32](length=count * n, fill=Float32(0))
    if not x0_lent:
        var given = f5_lent[DType.float32](x0, (count if batched else 1) * n)
        for k in range(count * n):  # admission: the starts
            starts[k] = given[k if batched else k % n]
    var taken = AskedObjective()
    swap(taken, asked)
    var none = RulePrograms()
    var solve = ruled_asked_run[not MEMBER_ROUTE_COLUMN_HOST](p, starts, x0 if x0_lent else 0, count, List[Float32](), LentParts(),
                                                              taken^, none, where)
    var kept = RowAnswers(there)
    var s = ruled_told(solve.run, n, count, kept)
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if there:
            # x and jac from the solve's rows into the answers' own device words, by the rows' one gather (they came home and
            # went up again: lane w1318)
            for t in range(count):  # driver-loop: over the starts (PACK of their info rows)
                for k in range(MI_LEN):  # small-loop(one info row)
                    info[t * MI_LEN + k] = s.info(t, k)
            var ctx = _opt_ctx()
            var x_view = device_view[DType.float32](ctx, x_addr, count * n)
            var g_view = device_view[DType.float32](ctx, g_addr, count * n)
            opt_rows_launch[DType.float32](ctx, kept.rows[0], x_view, 0, n, rules_row(n), count)
            opt_rows_launch[DType.float32](ctx, kept.rows[0], g_view, n, n, rules_row(n), count)
            publish_words(ctx, x_addr, count * n, MEMBER_F32)
            publish_words(ctx, g_addr, count * n, MEMBER_F32)
            ctx.synchronize()
            _ = x_view^  # views: the words are the answer's own
            _ = g_view^
            _ = len(kept.rows)  # the solve's rows, read by the launches until the wait
            return
    var row = rules_row(n)
    var x = f5_singles(x_addr)
    var g = f5_singles(g_addr)
    for t in range(count):  # driver-loop: over the starts (PACK of their answers, from the rows into the fields)
        for j in range(n):  # PACK: one start's vectors
            x[unsafe_offset=t * n + j] = s.words[t * row + j]
            g[unsafe_offset=t * n + j] = s.words[t * row + n + j]
        for k in range(MI_LEN):  # small-loop(one info row)
            info[t * MI_LEN + k] = s.info(t, k)


def _minimize_ruled(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, program: Int, where: String, result: Int, lent: Int) raises:
    """minimize with constraints that are programs (lane w750; scipy's {'type': 'eq' or 'ineq', 'fun': ...}): SLSQP on
    this library's column (optimize/rules_fn_run.mojo), linear rows and bounds beside them. `lent` as `_minimize_on`'s (lane
    w1318: the starts and the objective's args are read where they lie, and x and jac stay there; they came home before)."""
    if q[unsafe_offset=_I_METHOD] >= 0 and q[unsafe_offset=_I_METHOD] != MIN_SLSQP:
        raise Error("ValueError: " + where + ": eq_constraint and ineq_constraint need method='SLSQP', 'trust-constr', "
                    + "'COBYLA' or 'COBYQA'")
    if program == 0:
        raise Error("ValueError: " + where + ": eq_constraint and ineq_constraint need the objective as a "
                    + "mojolearn.optimize.UserObjective too")
    if f[unsafe_offset=_F_JAC_GIVEN] != 0.0 and f[unsafe_offset=_F_JAC] == 0.0:
        raise Error("TypeError: " + where + ": jac must be None or True: the objective's exact gradient is used")
    var xs = _admitted(q, 0, "x0", where)
    var batch = OptCallBatch()
    var batched = opt_batched(xs, 1, batch, "x0", where)
    var n = opt_tail(xs, 0, batched)
    var B = batch.size if batched else 1
    if B < 1:
        raise Error("ValueError: " + where + ": the batch is empty")
    var bound = LentParts()  # the args that lie on the device
    var args = _user_args(a, q, f, lent, bound)
    var asked = asked_objective_of(program)  # lane w1254: `on`: its program calls the library, and is solved in rounds
    var plan = List[Float32]()
    if asked.on:
        plan = asked.begin(n, args.copy(), bound, True, where)
        bound = LentParts()  # (the replay's to read: a tape holds no args)
    else:
        plan = opt_with_args_laid(_objective_plan(program, where, "fun must be a mojolearn.optimize.UserObjective"), args,
                                  where, bound)
    opt_one_value(plan, where, "the objective")
    # (lane w813: a NonlinearConstraint too)
    var rules = rule_programs(q[unsafe_offset=_I_EQ_PROGRAM], q[unsafe_offset=_I_EQ_PROGRAM + 1], n, where, _rule_args(a, q, f))
    if um_plan_header(plan, UH_D) != n:
        raise Error("ValueError: " + where + ": x0 holds " + String(n) + " variables; the objective's program takes "
                    + String(um_plan_header(plan, UH_D)) + " (the words of its inputs)")
    var given = _options(a, q)
    var notices = List[String]()
    var kept = _kept_hessian(a, q, f)
    if kept != 0:
        notices.append("Method SLSQP does not use Hessian information (hess).")
    var ignored = rules.ignored()
    if ignored.byte_length() > 0:
        notices.append(ignored^)
    var opts = _min_options(given, True, True, n, f[unsafe_offset=_F_TOL_GIVEN] != 0.0, f[unsafe_offset=_F_TOL], where, notices)
    var p = RuledProblem(n)
    p.maxiter = opts.maxiter if given.has("maxiter") else 100
    p.maxls = opts.maxls
    p.acc = opts.ftol if f[unsafe_offset=_F_TOL_GIVEN] != 0.0 or given.has("ftol") else 1.0e-6
    var held = _LinearHeld()
    var block = _sqp_block(a, q, n, where, p.meq, p.mineq, held)
    if held.asked:
        notices.append(constraint_ignored(False, True, False))
    var rows = (p.meq + p.mineq) * (n + 1)
    for k in range(rows):  # admission: the linear rows
        p.linear.append(block[k])
    for k in range(2 * n):  # admission: the bounds
        p.bounds[k] = block[rows + k]
    var rounds = asked.on or rules.asks()
    if not rounds:  # (`ruled_asked_run` sizes its own)
        p.slots_of(plan, rules.eq, rules.iq)
        p.eq_scheme = Int(rules.schemes[DF_EQ_JAC])
        p.iq_scheme = Int(rules.schemes[DF_IQ_JAC])
    var start_at = a[unsafe_offset=0] if lent & 1 != 0 else 0  # the starts where they lie on the device (0: host words)
    var starts = List[Float32](length=B * n, fill=Float32(0))
    if start_at == 0:
        var src = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=0])
        for k in range(B * n):  # admission: the starts
            starts[k] = src[unsafe_offset=k]
    var must = _held_rows(n, block, p.meq, held)
    if len(must) > 0:  # (keep_feasible is not held by SLSQP; x0 must meet it)
        if starts_broken[not MEMBER_ROUTE_COLUMN_HOST](Int(starts.unsafe_ptr()), start_at, B, n, must, List[Float32]()) != 0:
            raise Error(HELD_OUTSIDE)
    if len(rules.keep) > 0:
        var inside = True
        if rules.iq_asked.on:
            inside = starts_asked_held[not MEMBER_ROUTE_COLUMN_HOST](starts, start_at, B, n, rules.iq, rules.iq_asked, rules.keep, where)
        else:
            inside = starts_held[not MEMBER_ROUTE_COLUMN_HOST](starts, start_at, B, n, rules.iq, rules.keep)
        if not inside:
            raise Error(HELD_OUTSIDE)
    var s = RuledAnswer(n, List[Float32]())
    var stays = RowAnswers(lent != 0)
    if rounds:
        var solve = ruled_asked_run[not MEMBER_ROUTE_COLUMN_HOST](p, starts, start_at, B, plan, bound, asked^, rules, where)
        s = ruled_told(solve.run, n, B, stays)
    else:
        var r = ruled_run[not MEMBER_ROUTE_COLUMN_HOST](p, starts, start_at, B, plan, rules.eq, rules.iq, bound)
        s = ruled_told(r, n, B, stays)
    var one = _per_problem(batched, B)
    var row = rules_row(n)
    var x = List[Float32](capacity=B * n)
    var g = List[Float32](capacity=B * n)
    var funs = List[Float32](capacity=B)
    var codes = List[Float32](capacity=B)
    var texts = List[String]()
    for t in range(B):  # driver-loop: over the starts (PACK of their answers)
        if not stays.there:
            for j in range(n):  # PACK: one start's vectors
                x.append(s.words[t * row + j])
                g.append(s.words[t * row + n + j])
        funs.append(s.fun(t))
        codes.append(Float32(opt_min_status(s.code(t), False, True)))
        codes.append(Float32(1 if s.ok(t) else 0))
        texts.append(opt_min_message(s.code(t), False, True))
    var fields = List[ResultArray]()
    if stays.there:
        stays.row(fields, "x", 0, n, row, B, opt_out_shape(batched, B, n))
        stays.row(fields, "jac", n, n, row, B, opt_out_shape(batched, B, n))
    else:
        fields.append(opt_put("x", x, 0, opt_out_shape(batched, B, n)))
        fields.append(opt_put("jac", g, 0, opt_out_shape(batched, B, n)))
    fields.append(opt_put("fun", funs, 0, one))
    fields.append(opt_put_column("status", codes, 0, 2, one, False))
    fields.append(opt_put_column("success", codes, 1, 2, one, True))
    fields.append(f5_text_field("message", texts, _rank(batched)))
    fields.append(opt_put_column("nit", s.words, 2 * n + MI_ITER, row, one, False))
    fields.append(opt_put_column("nfev", s.words, 2 * n + MI_NFEV, row, one, False))
    fields.append(opt_put_column("njev", s.words, 2 * n + MI_NFEV, row, one, False))
    stays.give(fields)
    opt_mint_noted(fields^, notices, MEMBER_NOTICE_CATEGORY_OPTIMIZE, result)


def _other_name(method: Int) -> String:
    """scipy's spelling of a method that optimize/minimize_methods_entry.mojo does not run."""
    if method == MIN_SLSQP:
        return "SLSQP"
    if method == MIN_LBFGS:
        return "L-BFGS-B"
    if method == MIN_NELDER_MEAD:
        return "Nelder-Mead"
    return "COBYLA" if method == MIN_COBYLA else "COBYQA"


def _kept_hessian(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr) -> Int:
    """What minimize's hess asks for: 1 BFGS, 2 SR1, by the word or by the object (hess_strategy); else the word's code."""
    if a[unsafe_offset=_A_STRATEGY] != 0 and q[unsafe_offset=_I_DIREC] > 0:
        return Int(f5_floats(a[unsafe_offset=_A_STRATEGY])[unsafe_offset=QY_KIND])
    return Int(f[unsafe_offset=_F_HESS])


def _difference_of(hess: Int) -> Int:
    """The scheme (difference_body.mojo DIFF_FORWARD, _CENTRAL, _COMPLEX) of hess's word: 3 '2-point', 4 '3-point', 5 'cs'."""
    return hess - 2 if hess > 2 else DIFF_EXACT


def _hess_settings_read(a: F5IntPtr, f: F5FloatPtr, where: String) raises:
    """A hess_ argument that the formula named by hess does not have, or that no formula is there to read, is refused, as
    SciPy's BFGS and SR1 refuse a keyword they lack. (A denominator of 0 is an inner call's: not given.)"""
    var bfgs = f[unsafe_offset=_F_HESS] == 1.0
    var sr1 = f[unsafe_offset=_F_HESS] == 2.0
    var name = String("")
    if (f[unsafe_offset=_F_HESS_INIT] != 0.0 or a[unsafe_offset=_A_HESS_MATRIX] != 0) and not bfgs and not sr1:
        name = "hess_init_scale and hess_init_matrix are settings of hess='BFGS' and 'SR1'"
    elif f[unsafe_offset=_F_HESS_DAMP] != 0.0 and not bfgs:
        name = "hess_exception_strategy is a setting of hess='BFGS'"
    elif f[unsafe_offset=_F_HESS_CURVATURE] != 0.0 and not bfgs:
        name = "hess_min_curvature is a setting of hess='BFGS'"
    elif f[unsafe_offset=_F_HESS_DENOMINATOR] != 0.0 and f[unsafe_offset=_F_HESS_DENOMINATOR] != 1e-08 and not sr1:
        name = "hess_min_denominator is a setting of hess='SR1'"
    if name.byte_length() > 0:
        raise Error("TypeError: " + where + ": " + name + ", which is not asked for")


def _strategy(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, where: String) raises -> List[Float64]:
    """The settings of the kept Hessian as an object states them (optimize/quasi_strategy.mojo): hess_strategy itself, or the
    hess_ arguments."""
    if a[unsafe_offset=_A_STRATEGY] != 0:
        if f[unsafe_offset=_F_HESS] != 0.0:
            raise Error("TypeError: " + where + ": give hess or hess_strategy, one of them")
        var given = f5_lent[DType.float64](a[unsafe_offset=_A_STRATEGY], q[unsafe_offset=_I_DIREC])
        if not strategy_whole(given):
            raise Error("ValueError: " + where + ": hess_strategy must be the strategy of a mojolearn.optimize.BFGS or SR1")
        return given^
    var s = List[Float64](length=QY_HEAD, fill=0.0)
    s[QY_KIND] = f[unsafe_offset=_F_HESS]
    s[QY_DAMP] = f[unsafe_offset=_F_HESS_DAMP] if f[unsafe_offset=_F_HESS] == 1.0 else 0.0
    s[QY_CURVED] = f[unsafe_offset=_F_HESS_CURVATURE]
    s[QY_LEAST] = f[unsafe_offset=_F_HESS_CURVATURE + 1]
    s[QY_DENOMINATOR] = f[unsafe_offset=_F_HESS_DENOMINATOR]
    s[QY_FORM] = f[unsafe_offset=_F_HESS_INIT]
    s[QY_SCALE] = f[unsafe_offset=_F_HESS_INIT + 1]
    if a[unsafe_offset=_A_HESS_MATRIX] != 0:
        s[QY_FORM] = 2.0
        s[QY_ORDER] = Float64(q[unsafe_offset=_I_HESS_INV0])
        var matrix = f5_lent[DType.float32](a[unsafe_offset=_A_HESS_MATRIX], q[unsafe_offset=_I_HESS_INV0] * q[unsafe_offset=_I_HESS_INV0])
        for k in range(len(matrix)):  # admission: the matrix
            s.append(Float64(matrix[k]))
    return s^


def _trust_rules(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, n: Int, plan_words: Int, where: String,
                 mut block: List[Float32], mut asked: AskedObjective) raises -> TrustRules:
    """What trust-constr takes beside minimize's linear rows (lane w813): constraints that are programs, the settings of a
    Hessian kept by BFGS or SR1 (scipy's HessianUpdateStrategy classes: their defaults and refusals), and the bounds of
    `block` (`_sqp_block`) that are held inside. `asked` (lane w1254): the objective where its program calls the library,
    taken here: its Hessian's products are `asked_scheme`'s; and a constraint's that does is a matrix kept by BFGS or SR1,
    SciPy's own default of a NonlinearConstraint."""
    var rules = TrustRules()
    var programs = rule_programs(q[unsafe_offset=_I_EQ_PROGRAM], q[unsafe_offset=_I_EQ_PROGRAM + 1], n, where, _rule_args(a, q, f))
    if programs.asks():
        if programs.hess_named:
            raise Error("ValueError: " + where + ": the Hessian of a NonlinearConstraint whose program calls a function of the "
                        + "library is kept by hess='BFGS' or 'SR1' (None: BFGS): hess='exact' and the differences are not "
                        + "available for it")
        programs.differ()
        if programs.eq_asked.on:
            programs.schemes[DF_EQ_HESS] = Float32(DIFF_KEPT)
        if programs.iq_asked.on:
            programs.schemes[DF_IQ_HESS] = Float32(DIFF_KEPT)
        if len(programs.learning) == 0:
            var plain = List[Float64](length=QY_HEAD, fill=0.0)  # (scipy's BFGS(): init_scale 'auto')
            plain[QY_KIND] = 1.0
            plain[QY_DENOMINATOR] = 1e-8
            programs.learning = kept_words(plain, n, where, "a constraint's ")
        swap(rules.eq_asked, programs.eq_asked)
        swap(rules.iq_asked, programs.iq_asked)
    swap(rules.eq, programs.eq)
    swap(rules.iq, programs.iq)
    swap(rules.keep, programs.keep)
    swap(rules.schemes, programs.schemes)
    swap(rules.steps, programs.steps)
    swap(rules.learning, programs.learning)
    rules.strict = _strict_bounds(a, q, n, block)
    rules.plan_words = plan_words
    var kept = _kept_hessian(a, q, f)
    if asked.on:
        rules.plan_words = 0
        swap(rules.asked, asked)
        if _difference_of(kept) == DIFF_COMPLEX:
            raise Error("ValueError: " + where + ": " + HESS_CS_ASKED)
    if kept != 1 and kept != 2:
        rules.schemes[DF_HESS] = Float32(asked_scheme(_difference_of(kept)) if rules.asked.on else _difference_of(kept))
        return rules^
    rules.quasi = _kept_settings(a, q, f, n, where)
    return rules^


def _strict_bounds(a: F5IntPtr, q: F5IntPtr, n: Int, mut block: List[Float32]) raises -> List[Float32]:
    """The bounds that keep_feasible holds (the third column of minimize's `bounds`), lower then upper, an infinity for each
    of the others; empty: none. Each is moved outward by one float32, there and in `block`, whose last 2 n words are the
    bounds: scipy's `np.nextafter`, so a start on a bound is inside it. A variable whose two bounds are one number is an
    equality, which is not held so. `_fill_bounds` has admitted the shape."""
    var strict = List[Float32]()
    if a[unsafe_offset=4] == 0:
        return strict^
    if _shape(q, 4)[1] != 3:
        return strict^
    var flags = f5_lent[DType.float32](a[unsafe_offset=4], 3 * n)
    var at = len(block) - 2 * n
    strict.resize(2 * n, _inf32())
    var any = False
    for j in range(n):  # admission: over the variables' bounds
        strict[j] = -_inf32()
        var low = block[at + j]
        var high = block[at + n + j]
        if flags[3 * j + 2] == Float32(0) or low == high:
            continue
        if abs(low) < Float32(1.0e30):
            block[at + j] = nnext[DType.float32](low, False).w
            strict[j] = block[at + j]
            any = True
        if abs(high) < Float32(1.0e30):
            block[at + n + j] = nnext[DType.float32](high, True).w
            strict[n + j] = block[at + n + j]
            any = True
    if not any:
        strict.clear()
    return strict^


def _kept_settings(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, n: Int, where: String) raises -> List[Float32]:
    """The words (optimize/words.mojo KF_*) of the objective's kept Hessian, by whichever method reads it."""
    return kept_words(_strategy(a, q, f, where), n, where, "hess_")


def _minimize(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, table: NativeDescriptorCall, result: Int) raises:
    """minimize over arrays that may lie on the device (lane w922: x0, args_0, args_1): every method reads them there. (COBYLA,
    COBYQA and SLSQP with constraints that are programs were given host copies here until lane w1318: their starts are now
    scaled, tested and moved inside their bounds on the device, optimize/free_body.mojo `free_start_unit`; Nelder-Mead's and
    Powell's notice of a start outside its bounds and a LinearConstraint's keep_feasible with SLSQP are asked there too, lane
    w1332, optimize/start_test_body.mojo.) A call lent nothing pays the three bit tests."""
    var lent = _lent_bit(q, 0, 0) | _lent_bit(q, 1, 1) | _lent_bit(q, 2, 2)
    if opt_args_there(q, I_ARGS) > 0:  # an inner request's args, which are the program's (`_user_args`)
        lent |= 2
    _minimize_on(a, q, f, table, result, lent)


def _minimize_on(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, table: NativeDescriptorCall, result: Int, lent: Int) raises:
    """The door's `_opt_minimize` (:1052-1202), in its order. Bit k of `lent`: array k (x0, args_0, args_1) is on the
    device."""
    var where = _where("minimize")
    # the objective (the door's `_min_objective`): a built-in name, a UserObjective state, or a program record
    var named = Int(f[unsafe_offset=_F_FUN])
    var program = q[unsafe_offset=_I_OBJECTIVE] if q[unsafe_offset=_I_OBJECTIVE] != 0 else q[unsafe_offset=_I_FUN_OBJECTIVE]  # user_objective, else fun
    # parity-api audit: the words that refuse a state of another class, in the parameter that gave it (fun's are its
    # kind texts' head, core/schema/functions/optimize.json)
    var wrong = String("user_objective must be a mojolearn.optimize.UserObjective") if q[unsafe_offset=_I_OBJECTIVE] != 0 else String(
        "fun must name a built-in objective ('rosenbrock', 'quadratic', 'least_squares', 'logistic') or be a "
        + "mojolearn.optimize.UserObjective")
    var states = (1 if q[unsafe_offset=_I_OBJECTIVE] != 0 else 0) + (1 if q[unsafe_offset=_I_FUN_OBJECTIVE] != 0 else 0)
    var records = (1 if a[unsafe_offset=5] != 0 else 0) + (1 if a[unsafe_offset=6] != 0 else 0) + (1 if a[unsafe_offset=7] != 0 else 0)
    if f[unsafe_offset=_F_INNER] != 0.0:
        records = 0
    if records != 0 and records != 3:
        raise Error("TypeError: " + where + ": a program record is the tuple (int_words, float_words, parameters)")
    var forms = (1 if named >= 0 else 0) + states + (1 if records == 3 else 0)
    if forms == 0:
        # parity-api (2026-12-09): the library's words (was Python's "minimize() missing 1 required positional
        # argument: 'fun'", which a C caller giving fun=None, or no fun, never wrote)
        raise Error("TypeError: " + where + ": no objective: give fun (a built-in objective's name: 'rosenbrock', "
                    + "'quadratic', 'least_squares', 'logistic'; or a mojolearn.optimize.UserObjective), "
                    + "user_objective (a UserObjective) or the user_objective record arrays")
    if forms > 1:
        raise Error("TypeError: " + where + ": fun is one objective: give fun (a built-in objective's name), "
                    + "user_objective (a UserObjective) or the user_objective record arrays, not two")
    _hess_settings_read(a, f, where)
    var method = q[unsafe_offset=_I_METHOD]
    if q[unsafe_offset=_I_FACTOR] != 0 and method != MIN_TRUST_CONSTR:
        raise Error("ValueError: " + where + ": factorization_method is an option of method='trust-constr'")
    var without = opt_free_method(method)  # lane w787: COBYLA and COBYQA (optimize/free_fn_run.mojo)
    var products = q[unsafe_offset=_I_HESSP]  # lane w1354: hessp's program, 0 for none
    var matrix = q[unsafe_offset=_I_HESS]  # lane w1432: hess's program, which goes where hessp's does
    var hess_name = String("fhess") if f[unsafe_offset=_F_INNER] != 0.0 else String("hess")  # (an inner request: fmin_ncg's)
    if matrix != 0:
        _hess_admitted(method, a, products, named, where)
        products = matrix
    elif products != 0:
        _hessp_admitted(method, f, named, where)
    if (q[unsafe_offset=_I_EQ_PROGRAM] != 0 or q[unsafe_offset=_I_EQ_PROGRAM + 1] != 0) and not without and method != MIN_TRUST_CONSTR:
        _minimize_ruled(a, q, f, program, where, result, lent)  # lane w750: constraints that are programs
        return
    var kind = named if named >= 0 else OBJ_USER
    # lane w1245: which evaluator a UserObjective's program takes, decided once here. A program its construction lowered
    # answers at one length word and goes on as before; one that calls the library is solved in rounds: L-BFGS-B and
    # Nelder-Mead by optimize/asked_run.mojo, every other method by its asking unit (lane w1254: optimize/asked_search.mojo)
    var asked = AskedObjective()
    if program != 0 and named < 0:
        asked = asked_objective_of(program)
        if products != 0 and not asked.on and asked_calls(products):
            # lane w1418 (audit w1408's task T4): hessp's OWN program calls the library beside an objective that does not.
            # It cannot be lowered to a plan beside the objective's, so both are replayed by the rounds, the objective too
            # (`asked_objective_of(.., True)`; where that objective is no program saved at a path, `on` stays False and the
            # lowering refuses hessp's program in its words, as before). One reading of hessp's record more, for a call
            # that gives a hessp beside an objective that calls nothing
            asked = asked_objective_of(program, True)
    var has_constraints = a[unsafe_offset=3] != 0 and f5_count(_shape(q, 3)) > 0
    if method < 0:
        # lane w641 (T1 of docs/plans/SCIPY_NUMPY_ALIGNMENT_2026-12-21.md), w730: method=None, SciPy's rule
        # (scipy/optimize/_minimize.py:600-606): constraints SLSQP, else bounds L-BFGS-B, else BFGS
        method = MIN_SLSQP if has_constraints else (MIN_LBFGS if a[unsafe_offset=4] != 0 else MIN_BFGS)
    var slsqp = method == MIN_SLSQP
    var lbfgs = method == MIN_LBFGS or slsqp
    var other = method >= MIN_BFGS  # lane w730: optimize/minimize_methods_entry.mojo's methods
    if f[unsafe_offset=_F_JAC_GIVEN] != 0.0 and (f[unsafe_offset=_F_JAC] == 0.0 or method == MIN_NELDER_MEAD or method == MIN_POWELL or without):
        raise Error("TypeError: " + where + ": jac must be None, or True for a method that uses the gradient (every "
                    + "one but Nelder-Mead, Powell, COBYLA and COBYQA): the objectives' analytic gradients are used; a "
                    + "Python function is never called during the solve")
    # lane w641 (T1): bounds are honoured by every method that takes them (L-BFGS-B's projected method and
    # Nelder-Mead's clip, optimize/min_body.mojo; SLSQP's rows; TNC's box and Powell's bounded lines)
    if a[unsafe_offset=4] != 0 and other and not opt_method_bounds(method):
        # SciPy warns "Method BFGS cannot handle bounds." and solves without them: another problem's answer
        raise Error("ValueError: " + where + ": Method " + opt_method_name(method) + " cannot handle bounds: use "
                    + "'L-BFGS-B', 'TNC', 'SLSQP', 'Powell', 'Nelder-Mead', 'trust-constr', 'COBYLA' or 'COBYQA'")
    # lane w730a: trust-constr reads SLSQP's block, constraint rows and bounds; so do COBYLA and COBYQA
    var constr = method == MIN_TRUST_CONSTR or without
    var bounded = a[unsafe_offset=4] != 0 and not slsqp
    if not slsqp and not constr and a[unsafe_offset=3] != 0:
        var cs = _shape(q, 3)
        if f5_count(cs) > 0:
            raise Error("ValueError: " + where + ": constraints need method='SLSQP', 'trust-constr', 'COBYLA' or "
                        + "'COBYQA'")
    # lane w730a: SciPy's options that are arrays, minimize's own arguments
    if a[unsafe_offset=_A_HESS_INV0] != 0 and method != MIN_BFGS:
        raise Error("ValueError: " + where + ": hess_inv0 is an option of method='BFGS'")
    var kept = _kept_hessian(a, q, f)  # lane w813: hess='BFGS' (1) or 'SR1' (2), or the object
    if a[unsafe_offset=_A_STRATEGY] != 0 and a[unsafe_offset=_A_DIREC] != 0:
        raise Error("ValueError: " + where + ": direc is an option of method='Powell', which takes no hess_strategy")
    if kept != 0 and method == MIN_DOGLEG:  # SciPy's words: the two that factor the Hessian take a function alone
        raise Error("ValueError: Hessian is required for dogleg minimization")
    if kept != 0 and method == MIN_TRUST_EXACT:
        raise Error("ValueError: Hessian matrix is required for trust region exact minimization.")
    if a[unsafe_offset=_A_DIREC] != 0 and method != MIN_POWELL:
        raise Error("ValueError: " + where + ": direc is an option of method='Powell'")
    if (a[unsafe_offset=_A_SCALE] != 0 or a[unsafe_offset=_A_OFFSET] != 0) and method != MIN_TNC:
        raise Error("ValueError: " + where + ": scale and offset are options of method='TNC'")
    if a[unsafe_offset=_A_SIMPLEX] != 0 and method != MIN_NELDER_MEAD:
        raise Error("ValueError: " + where + ": initial_simplex is an option of method='Nelder-Mead'")
    var batch = OptCallBatch()
    var xs = _admitted(q, 0, "x0", where)
    var bx = opt_batched(xs, 1, batch, "x0", where)
    var n = opt_tail(xs, 0, bx)
    # the objective's data: args_0, args_1 (arrays) and args_2 (logistic's alpha), Python's args tuple
    var given0 = a[unsafe_offset=1] != 0
    var given1 = a[unsafe_offset=2] != 0
    var given2 = q[unsafe_offset=_I_ALPHA_GIVEN] != 0
    if (given1 and not given0) or (given2 and not given1):
        raise Error("TypeError: " + where + ": args is a tuple: args_1 needs args_0 and args_2 needs args_1")
    var k = (1 if given0 else 0) + (1 if given1 else 0) + (1 if given2 else 0)
    var count = k
    var want = 0 if (kind == OBJ_ROSENBROCK or kind == OBJ_USER) else 2
    var alpha = Float64(0)
    if kind == OBJ_LOGISTIC and k == 3:
        alpha = f[unsafe_offset=_F_ALPHA]
        opt_nonneg(alpha, "args[2] (alpha)", where)
        k = 2
    if k != want and kind != OBJ_USER:  # a program's args are its last inputs (`_user_args`)
        raise Error("ValueError: " + where + ": the objective takes " + String(want) + " data arrays in args, got "
                    + String(count))
    if kind == OBJ_ROSENBROCK and n < 2:
        raise Error("ValueError: " + where + ": rosenbrock needs at least 2 variables")
    var stub = List[Float32](length=1, fill=Float32(0))
    var A_addr = Int(stub.unsafe_ptr())
    var b_addr = Int(stub.unsafe_ptr())
    var A = List[Int]()
    var rhs = List[Int]()
    if want == 2:
        A = _admitted(q, 1, "args[0]", where)
        rhs = _admitted(q, 2, "args[1]", where)
        A_addr = a[unsafe_offset=1]
        b_addr = a[unsafe_offset=2]
    var m = 0
    var plan = List[Float32]()
    var bound = LentParts()  # lane w922: the program's args on the device, and their places in the plan
    if kind == OBJ_USER:
        # A is the program's plan (shared by every start), m its scratch words (the door's optimize_usermodel_buf)
        var args = _user_args(a, q, f, lent, bound)  # (lane w829)
        if products != 0:
            if asked.on:
                # audit w1408: replayed by the rounds as the objective is, in the place of its second derivative
                asked.matrix = matrix != 0  # lane w1432: hess's program, whole
                asked.product = asked_product_of(products, n, len(args) + bound.room, where) if matrix == 0 else asked_matrix_of(
                    matrix, n, len(args) + bound.room, hess_name, where)
            elif bound.any():  # (both programs are bound on the host: args lent on the device come home, counted)
                args = _args_home(a, q, f, lent)
                bound = LentParts()
        if asked.on:
            # lane w1245: the problem's first tape stands where a plan does (usermodel/asked.mojo THE TAPE). Lane w1252:
            # the args a session lent on the device are the replay's to read there (`bound`, before its places are
            # moved into a plan's words below: a tape holds no args)
            plan = asked.begin(n, args.copy(), bound, lbfgs, where)
        else:
            plan = opt_with_args(_user_plan(a, q, program, where, wrong), args, where, bound.room)
        for t in range(len(bound.at)):  # small-loop(the args on the device: none, one or two)
            bound.at[t] += len(plan) - len(args)  # a bound program's last words are its args (usermodel/lower.mojo)
        opt_one_value(plan, where, "the objective")  # lane w730: a vector output's first word was minimized unsaid
        var product_words = 0
        if products != 0 and not asked.on:
            var product = _hessp_plan(products, args, n, where) if matrix == 0 else _hess_plan(
                matrix, args, n, method == MIN_DOGLEG or method == MIN_TRUST_EXACT, hess_name, where)
            product_words = um_plan_header(product, UH_SLOTS)
            plan = plan_with_product(plan, product)
        A_addr = Int(plan.unsafe_ptr())
        var d = user_variables(A_addr)
        if d != n:
            raise Error("ValueError: " + where + ": x0 holds " + String(n) + " variables; the objective's program "
                        + "takes " + String(d) + " (the words of its inputs)")
        m = max(user_scratch(A_addr), product_words)  # (one scratch serves an evaluation of either program)
    var bA = False
    var bb = False
    if want == 2:
        bA = opt_batched(A, 2, batch, "args[0]", where)
        bb = opt_batched(rhs, 1, batch, "args[1]", where)
        var rows = opt_tail(A, 0, bA)
        opt_check_dim(opt_tail(A, 1, bA), n, "args[0]'s columns", where)
        opt_check_dim(opt_tail(rhs, 0, bb), rows if kind != OBJ_QUADRATIC else n, "args[1]", where)
        if kind == OBJ_QUADRATIC:
            opt_check_dim(rows, n, "args[0]'s rows", where)
        else:
            m = rows
    var given = _options(a, q)
    var notices = List[String]()
    var reads_hess = method == MIN_NEWTON_CG or (method >= MIN_DOGLEG and method <= MIN_TRUST_CONSTR)
    if kept != 0 and not reads_hess:  # scipy's words, once per call
        notices.append("Method " + (opt_method_name(method) if other and not without else _other_name(method))
                       + " does not use Hessian information (hess).")
    var opts = _MinOptions(lbfgs, n)
    if not other:
        opts = _min_options(given, lbfgs, slsqp, n, f[unsafe_offset=_F_TOL_GIVEN] != 0.0, f[unsafe_offset=_F_TOL], where, notices)
    if slsqp:
        # scipy's SLSQP defaults where the caller set none: maxiter 100, ftol (its acc) 1e-6
        if not given.has("maxiter"):
            opts.maxiter = 100
        if f[unsafe_offset=_F_TOL_GIVEN] == 0.0 and not given.has("ftol"):
            opts.ftol = 1.0e-6
    var sqp_meq = 0
    var sqp_mineq = 0
    var held = _LinearHeld()  # lane w838: LinearConstraint's keep_feasible
    var sqp_block = List[Float32](length=1, fill=Float32(0))  # one word, never read, without SLSQP
    var boxes = False
    var scaled = a[unsafe_offset=_A_SCALE] != 0 or a[unsafe_offset=_A_OFFSET] != 0  # TNC only (refused above for the others)
    if slsqp or constr:
        sqp_block = _sqp_block(a, q, n, where, sqp_meq, sqp_mineq, held)
        if held.asked and method != MIN_TRUST_CONSTR:
            notices.append(constraint_ignored(False, True, False))
    elif scaled:
        # lane w730a: the bounds (or their fill), then scale and offset; NaN: SciPy's default of that variable
        sqp_block = List[Float32](length=4 * n, fill=_nd_nan())
        _fill_bounds(a, q, n, MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(sqp_block.unsafe_ptr())))
        _tnc_words(a[unsafe_offset=_A_SCALE], q[unsafe_offset=_I_SCALE], n, 2 * n, "scale", where, sqp_block)
        _tnc_words(a[unsafe_offset=_A_OFFSET], q[unsafe_offset=_I_OFFSET], n, 3 * n, "offset", where, sqp_block)
    elif bounded and f[unsafe_offset=_F_INNER] != 0.0 and len(_shape(q, 4)) == 3:
        # shgo's searches, a box a start: lb then ub of each, one start behind another (words.mojo BOUNDED_EACH)
        sqp_block = f5_lent[DType.float32](a[unsafe_offset=4], f5_count(_shape(q, 4)))
        boxes = True
    elif bounded:
        # lane w641 (T1): lb then ub (2 n words), the block's bounds rows (no constraint rows: offset 0)
        sqp_block = List[Float32](unsafe_uninit_length=2 * n)  # every word is written by _fill_bounds
        _fill_bounds(a, q, n, MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(sqp_block.unsafe_ptr())))
    var is_batch = batch.size >= 0
    var B = batch.size if is_batch else 1
    if B < 1:
        raise Error("ValueError: " + where + ": the batch is empty")
    # what the call asks of its starts: SLSQP the linear rows that are held, Nelder-Mead and Powell the bounds
    var must = List[Float32]()
    var box = List[Float32]()
    if slsqp:
        must = _held_rows(n, sqp_block, sqp_meq, held)
    elif bounded and (method == MIN_NELDER_MEAD or method == MIN_POWELL):
        box = sqp_block.copy()
    var broken = 0
    if len(must) > 0 or len(box) > 0:
        broken = starts_broken[not MEMBER_ROUTE_COLUMN_HOST](a[unsafe_offset=0], a[unsafe_offset=0] if lent & 1 != 0 else 0,
                                                            B if bx else 1, n, must, box)
    if broken & START_ROW_BROKEN != 0:
        raise Error(HELD_OUTSIDE)
    if broken & START_OUTSIDE != 0:
        # SciPy's Nelder-Mead warns, then clips x0 into the bounds (the body clips); its Powell warns and starts there
        notices.append("Initial guess is not within the specified bounds")
    var a_words = n * n if kind == OBJ_QUADRATIC else m * n
    var b_words = n if kind == OBJ_QUADRATIC else m
    # lane w641a: each conditional word as a named local (a conditional inside a typed list literal does not compile,
    # the orchestrator's first local compile, 2026-12-21)
    var method_word = MIN_NELDER_MEAD
    if slsqp:
        method_word = MIN_SLSQP
    elif lbfgs:
        method_word = MIN_LBFGS
    var x0_stride = 0
    if bx:
        x0_stride = n
    var a_given = 0
    if bA:
        a_given = a_words
    var b_given = 0
    if bb:
        b_given = b_words
    if without:
        var p = FreeProblem(kind, n, m, B, is_batch)
        p.x0 = a[unsafe_offset=0]
        p.x0_stride = x0_stride
        # lane w1318: what lies on the device is read there. A program's args are its plan's last words (`bound`), the plan then
        # laid out with their places; one that calls the library has its own (`asked`)
        p.lent = lent if kind != OBJ_USER else lent & 1
        p.there = lent != 0
        var laid = List[Float32]()
        p.a = A_addr
        if bound.any() and not asked.on:
            laid = bound.whole(plan)
            p.a = Int(laid.unsafe_ptr())
            swap(p.bound, bound)
        p.a_words = max(len(plan), len(laid)) if kind == OBJ_USER else (a_words if want == 2 else 0)
        p.a_stride = a_given
        p.b = b_addr
        p.b_words = b_words if want == 2 else 0
        p.b_stride = b_given
        p.alpha = alpha
        p.meq = sqp_meq
        p.mineq = sqp_mineq
        p.tol_given = f[unsafe_offset=_F_TOL_GIVEN] != 0.0
        p.tol = f[unsafe_offset=_F_TOL]
        swap(p.block, sqp_block)
        var programs = rule_programs(q[unsafe_offset=_I_EQ_PROGRAM], q[unsafe_offset=_I_EQ_PROGRAM + 1], n, where, _rule_args(a, q, f))
        swap(p.eq, programs.eq)
        swap(p.iq, programs.iq)
        swap(p.eq_asked, programs.eq_asked)  # (lane w1254: the programs that call the library)
        swap(p.iq_asked, programs.iq_asked)
        if asked.on:
            swap(p.asked, asked)
            p.a_words = 0  # (no plan)
            p.m = 1
        var ignored = programs.ignored()
        if ignored.byte_length() > 0:
            notices.append(ignored^)
        free_minimize[not MEMBER_ROUTE_COLUMN_HOST](method, p, given, notices^, where, result)
        _ = len(laid)  # read through its address by the run's request
        _ = len(stub)
        _ = len(plan)
        return
    if other:
        # lane w730: BFGS, CG, Newton-CG, Powell, TNC: their options, table operation and RESULT
        var start = a[unsafe_offset=_A_HESS_INV0] if method == MIN_BFGS else a[unsafe_offset=_A_DIREC]  # 0: SciPy's identity
        if start != 0:
            opt_admit_start(method, start, q[unsafe_offset=_I_HESS_INV0] if method == MIN_BFGS else q[unsafe_offset=_I_DIREC], n, where, notices)
        var request = OptMinRequest(kind, a[unsafe_offset=0], A_addr, b_addr, n, m, B, is_batch, x0_stride, a_given, b_given, alpha,
                                    bounded, f[unsafe_offset=_F_TOL_GIVEN] != 0.0, f[unsafe_offset=_F_TOL], sqp_meq, sqp_mineq, start, scaled)
        request.lent = lent if kind != OBJ_USER else lent & 1  # (a program's args are `bound`'s, not addresses 1 and 2)
        swap(request.bound, bound)
        var rules = TrustRules()
        if method == MIN_TRUST_CONSTR:
            rules = _trust_rules(a, q, f, n, len(plan), where, sqp_block, asked)
            if products != 0:
                rules.schemes[DF_HESS] = Float32(DIFF_ASKED if rules.asked.on else DIFF_GIVEN)
            if rules.asked.on:
                request.bound = LentParts()  # (the args are the replay's to read, not a plan's)
            swap(rules.held, held.rows)
            # scipy's kind of the constraints' matrix: a program's is dense, as an array of rows is; bounds alone, or nothing,
            # are sparse (minimize_trustregion_constr.py)
            request.factor = _factor_kind(q, given, len(rules.eq) + len(rules.iq) > 0, has_constraints, where)
            if request.factor == TF_AUGMENTED:
                var system = system_plan(sqp_block, n, sqp_meq, sqp_mineq, where)
                request.plan = len(system)
                request.room = system_room(system)
                sqp_block.extend(system^)
        var scheme = _difference_of(kept) if reads_hess else DIFF_EXACT
        if products != 0:
            scheme = DIFF_ASKED if asked.on else DIFF_GIVEN  # (asked: an ASK_SECOND, which the rounds answer by hessp's program)
            if asked.on and (method == MIN_DOGLEG or method == MIN_TRUST_EXACT):
                scheme = DIFF_EXACT  # (these two form the matrix from such asks as they stand: trust_body.mojo `_form_hessian_asked`)
        if (kept == 1 or kept == 2) and reads_hess and method != MIN_TRUST_CONSTR:  # (these methods take no bounds)
            scheme = DIFF_KEPT
            sqp_block = _kept_settings(a, q, f, n, where)
        opt_minimize_method(request, method, given, sqp_block, notices^, table, where, result, rules, scheme, asked)
        _ = len(stub)
        _ = len(plan)
        return
    var bounded_word = 0
    if bounded:
        bounded_word = BOUNDED_EACH if boxes else 1
    if a[unsafe_offset=_A_SIMPLEX] != 0:
        var whole = _simplex_block(a, q, n, bounded, sqp_block, where)
        swap(sqp_block, whole)
        sqp_mineq = n + 1
        bounded_word = 1
    var ints: List[Int] = [n, m, B, method_word, kind, opts.maxiter, opts.maxfev, opts.maxcor, opts.maxls, x0_stride,
                           a_given, b_given, sqp_meq, sqp_mineq, bounded_word, opts.adaptive, 0]  # MW_BOUNDED, MW_ADAPTIVE, MW_EACH
    if opts.trace and is_batch:
        raise Error(opt_one_start(where))
    var floats: List[Float64] = [opts.gtol, opts.ftol, opts.xatol, opts.fatol, alpha]
    var fields = List[ResultArray]()
    var made = _Answers(lent != 0)
    var x_addr = made.field(fields, "x", MEMBER_F32, opt_out_shape(is_batch, B, n))
    # (a Nelder-Mead call answers no gradient: the words the operation writes are then an unfilled field of the call's own)
    var spare = List[ResultArray]()
    var g_addr = 0
    if lbfgs:
        g_addr = made.field(fields, "jac", MEMBER_F32, opt_out_shape(is_batch, B, n))
    else:
        spare.append(f5_field("jac", MEMBER_F32, opt_out_shape(is_batch, B, n), False))
        g_addr = f5_addr(spare[0])
    if lent != 0:
        ints.append((lent if kind != OBJ_USER else lent & 1) | 1 << 3 | (1 << 4 if lbfgs else 0))
        opt_bound_words(ints, bound)
    var info = List[Float32](length=B * MI_LEN, fill=Float32(0))
    var visited = List[ResultArray]()
    var first = List[Float32]()
    if opts.trace:
        # scipy's first point: x0 clipped into the bounds, or the first vertex of the caller's simplex
        first = f5_lent[DType.float32](a[unsafe_offset=_A_SIMPLEX], n)
        if len(first) == 0:
            first = lent_home(a[unsafe_offset=0], n) if lent & 1 != 0 else f5_lent[DType.float32](a[unsafe_offset=0], n)
            if bounded:
                for j in range(n):  # admission: the first point
                    first[j] = min(max(first[j], sqp_block[j]), sqp_block[n + j])
    if asked.on:
        # lane w1245: the same operation, run in rounds (optimize/asked_run.mojo); one host test a call for any other
        if opts.trace:  # lane w1264: Nelder-Mead's, the one method here that keeps its iterates, as the rounds pass
            var taken = AskedObjective()
            swap(taken, asked)
            var iterates = KeptIterates(MIN_NELDER_MEAD, first.copy())
            asked_simplex_solve[not MEMBER_ROUTE_COLUMN_HOST](ints, floats, a[unsafe_offset=0], lent & 1 != 0, sqp_block, taken^,
                                                              AskedAnswers(x_addr, 0, 0, lent != 0), info, iterates, where)
            visited.append(iterates.field(Int(info[MI_ITER]) - 1))
        elif slsqp:  # lane w1254
            var p = RuledProblem(n)
            p.maxiter = opts.maxiter
            p.maxls = opts.maxls
            p.acc = opts.ftol
            p.meq = sqp_meq
            p.mineq = sqp_mineq
            _asked_linear(p, sqp_block, asked, a[unsafe_offset=0], lent & 1 != 0, bx, B, x_addr, g_addr, lent != 0, info, where)
        else:
            var per = opt_min_per(ints)  # (the workspace the rounds keep, sized as the operation sizes its own)
            asked_minimize(table, a[unsafe_offset=0], x_addr, g_addr, info, Int(sqp_block.unsafe_ptr()), ints, floats, asked,
                           n, B, per, where)
    else:
        _ = native_descriptor_call(table, OPT_OP_MINIMIZE, [a[unsafe_offset=0], A_addr, b_addr, x_addr, g_addr,
                                                            Int(info.unsafe_ptr()), Int(sqp_block.unsafe_ptr())],
                                   ints, floats)
    if opts.trace and len(visited) == 0:
        visited.append(opt_iterates(table, OPT_OP_MINIMIZE, a[unsafe_offset=0], A_addr, b_addr, Int(sqp_block.unsafe_ptr()), ints,
                                    floats, first, 0, False, Int(info[MI_ITER]) - 1, 2))  # (nit counts the first simplex)
    _ = len(spare)
    _ = len(stub)
    _ = len(plan)
    _ = len(sqp_block)
    # PACK: scipy's OptimizeResult (jac for L-BFGS-B and SLSQP only, as the door)
    var one = _per_problem(is_batch, B)
    var funs = f5_field("fun", MEMBER_F32, one, False)
    var codes = f5_field("status", MEMBER_I32, one, False)
    var nits = f5_field("nit", MEMBER_I32, one, False)
    var nfevs = f5_field("nfev", MEMBER_I32, one, False)
    # njev (lane w530-t11, task T11; scipy's OptimizeResult.njev): L-BFGS-B and SLSQP evaluate the gradient with the
    # objective at every evaluation (optimize/min_body.mojo `_opt_lbfgs`, optimize/slsqp_body.mojo: each
    # opt_objective call asks for g), so the gradient evaluations are the info row's evaluation count; absent for
    # Nelder-Mead, which evaluates no gradient (scipy's has no njev there). One word a problem, copied in this PACK
    var njevs = f5_field("njev", MEMBER_I32, one, False)
    var njev_at = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=f5_addr(njevs))
    var nfev_at = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=f5_addr(nfevs))
    var oks = f5_field("success", MEMBER_U8, one, True)
    var ok_at = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=f5_addr(oks))
    var texts = List[String]()
    var at = Int(info.unsafe_ptr())
    for t in range(B):  # driver-loop: over the problems of the batch (PACK of the info rows)
        var row = opt_min_info_row(at, t, lbfgs, slsqp, f5_addr(funs), f5_addr(codes), f5_addr(nits),
                                   f5_addr(nfevs))
        ok_at[unsafe_offset=t] = UInt8(1) if row.success else UInt8(0)
        njev_at[unsafe_offset=t] = nfev_at[unsafe_offset=t]
        texts.append(opt_min_message(row.code, lbfgs, slsqp))
    _ = len(info)
    fields.append(funs^)
    fields.append(codes^)
    fields.append(oks^)
    fields.append(f5_text_field("message", texts, _rank(is_batch)))
    fields.append(nits^)
    fields.append(nfevs^)
    if lbfgs:
        fields.append(njevs^)
    if len(visited) > 0:
        fields.append(visited.pop())
    made.there.give_into(fields)
    if len(notices) > 0:
        # lane w641 (T1): SciPy's OptimizeWarning notices (unknown options; x0 outside Nelder-Mead's bounds)
        var categories = List[Int](length=len(notices), fill=MEMBER_NOTICE_CATEGORY_OPTIMIZE)
        result_notices_append(fields, notices, categories)
    f5_mint(fields^, result)


# ---------------------------------------------------------------- linear_sum_assignment (audit w550-a6a)


def _lsa(a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    """SciPy's `linear_sum_assignment(cost_matrix, maximize=False)` (scipy/optimize/_lsap.py's C module `_lsap`, in
    its order: a matrix of rank other than 2 refused in its words, then rectangular_lsap's NaN / -inf and infeasible
    refusals inside the body). The RESULT: row_ind and col_ind, int64 (SciPy's intp), min(nr, nc) each. Once per
    call: the body's one copy of the matrix (it transposes or negates that copy as SciPy does), the two index fields
    at their real size."""
    var shape = _shape(q, 0)
    if len(shape) != 2:
        raise Error("ValueError: expected a matrix (2-D array), got a " + String(len(shape)) + " array")
    var nr = shape[0]
    var nc = shape[1]
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if on_device(q[unsafe_offset=I_DTYPE]) and nr > 0 and nc > 0:  # lane w922: the matrix, and so the pairs, stay on the device
            var made = LentAnswers(True)
            var pairs = List[Int](length=1, fill=min(nr, nc))
            var rows_at = made.make(String("row_ind"), MEMBER_I64, pairs, 8 * pairs[0], 0)
            var cols_at = made.make(String("col_ind"), MEMBER_I64, pairs, 8 * pairs[0], 0)
            lsa_where_it_lies[True, True](_opt_ctx(), a[unsafe_offset=0], nr, nc, q[unsafe_offset=_I_MAXIMIZE] != 0, rows_at, cols_at)
            var there = List[ResultArray]()
            made.give_into(there)
            f5_mint(there^, result)
            return
    var rows = List[Int]()
    var cols = List[Int]()
    if nr > 0 and nc > 0:
        if a[unsafe_offset=0] == 0:
            raise Error("RuntimeError: mojolearn.optimize.linear_sum_assignment: the request layout differs")
        var ctx = List[DeviceContext]()
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            ctx.append(_opt_ctx())
        lsa_min(ctx^, a[unsafe_offset=0], nr, nc, q[unsafe_offset=_I_MAXIMIZE] != 0, rows, cols)
    var k = len(rows)
    var shape_k = List[Int](length=1, fill=k)
    var row_ind = f5_field(String("row_ind"), MEMBER_I64, shape_k, False)
    var col_ind = f5_field(String("col_ind"), MEMBER_I64, shape_k, False)
    var rp = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=f5_addr(row_ind))
    var cp = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=f5_addr(col_ind))
    for t in range(k):  # driver-loop: over the assigned pairs (the RESULT's PACK)
        rp[unsafe_offset=t] = Int64(rows[t])
        cp[unsafe_offset=t] = Int64(cols[t])
    var fields = List[ResultArray]()
    fields.append(row_ind^)
    fields.append(col_ind^)
    f5_mint(fields^, result)


def optimize_fn_run(operation: Int, aa: Int, pp: Int, ff: Int, result: Int) raises:
    """ONE public optimize function (an OPT_DOOR_* code) over the request's words (module note); its RESULT handle
    into `result`.

    Lane w1278, FLOAT32 TENSORS FOR THE FLOAT64 FUNCTIONS: linprog (c, A_ub, b_ub, A_eq, b_eq), milp (c) and
    linear_sum_assignment (cost_matrix) compute in float64 words and read a float64 array where it lies on the device
    (lane w922). A session's tensor is float32: lent there (the schema's "device_read" names F32 beside F64) it is widened
    where it lies, exactly, by one launch an array into device words of the call's own (core/lent_wide.mojo), and the
    function reads the one form it read; before, the session brought such a tensor home and the call cast it there. Every
    other call, and one of these three that is lent no array, makes the compares below and nothing else."""
    if operation == OPTIMIZE_FN_LSA or operation == 2 or operation == OPTIMIZE_FN_MILP:
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            var q = f5_ints(pp)
            var lends = 5 if operation == 2 else 1
            var lent = False
            for k in range(lends):  # small-loop(the arrays the schema lends: one, or linprog's five)
                lent = lent or on_device(q[unsafe_offset=I_DTYPE + k])
            if lent:
                var wide = LentWide(aa, OPTIMIZE_FN_ADDRESSES, pp, OPTIMIZE_FN_INTS)
                for k in range(lends):  # small-loop(the same arrays)
                    if on_device(q[unsafe_offset=I_DTYPE + k]):
                        wide.array(k, I_DTYPE + k, f5_count(_shape(q, k)))
                _optimize_fn_on(operation, wide.aa, wide.pp, ff, result)
                wide.keep()  # its words are read by the run above
                return
    _optimize_fn_on(operation, aa, pp, ff, result)


def _optimize_fn_on(operation: Int, aa: Int, pp: Int, ff: Int, result: Int) raises:
    """`optimize_fn_run`'s dispatch, over the request as its functions read it."""
    # (a digest_ over a field that stays on the device is not made: core/function_digest.mojo `digest_reads_device`,
    # the form the node join gave lane w922's need; the compile-time word this line asserted was never written)
    var a = f5_ints(aa)
    var q = f5_ints(pp)
    var f = f5_floats(ff)
    if operation == OPTIMIZE_FN_LSA:
        _lsa(a, q, result)  # no family table (module note)
        return
    if operation >= ODE_CLASS_FIRST and operation <= ODE_CLASS_LAST:  # lane w813: OdeSolution, ode, complex_ode
        ode_class_run(operation, a, q, f, f5_companion(a[unsafe_offset=_A_TABLE]), result)
        return
    if operation >= OPTIMIZE_FN_ODE_START:  # lane w804: the solver classes of scipy.integrate, a step a call
        if operation == OPTIMIZE_FN_ODE_START:
            ode_solver_start(a, q, f, f5_companion(a[unsafe_offset=_A_TABLE]), result)
        elif operation == OPTIMIZE_FN_ODE_STEP:
            ode_solver_step(a, q, f, f5_companion(a[unsafe_offset=_A_TABLE]), result)
        elif operation == OPTIMIZE_FN_ODE_DENSE:
            ode_dense_output(a, q, result)
        elif operation == OPTIMIZE_FN_ODE_EVALUATE:
            ode_dense_evaluate(a, q, f, f5_companion(a[unsafe_offset=_A_TABLE]), result)
        elif operation == OPTIMIZE_FN_SENSITIVITY:
            sensitivity_run(a, q, f, f5_companion(a[unsafe_offset=_A_TABLE]), result)
        elif operation == OPTIMIZE_FN_ROBUST:
            robust_run(a, q, f, result)
        elif operation == OPTIMIZE_FN_SHOOTING:
            shooting_run(a, q, f, f5_companion(a[unsafe_offset=_A_TABLE]), result)
        elif operation == OPTIMIZE_FN_SOLVE_IVP_VJP:  # lane S11: the gradient of a large stiff integration
            stiff_vjp_run(a, q, f, result)
        else:
            raise Error("RuntimeError: mojolearn.optimize: unknown operation " + String(operation))
        return
    if (operation >= SCALAR_FN_FIRST and operation <= SCALAR_FN_LAST) or operation >= OPTIMIZE_FN_BRENTH:
        scalar_fn_run(operation, a, q, f, result)  # lane w730: host functions on every column
        return
    if operation >= LSQ_FN_FIRST and operation <= LSQ_FN_LAST:
        lsq_fn_run(operation, a, q, f, result)
        return
    var table = f5_companion(a[unsafe_offset=_A_TABLE])
    if operation == 1:
        _qp(a, q, f, table, result)
    elif operation == 2:
        _linprog(a, q, f, table, result)
    elif operation == 3:
        _minimize(a, q, f, table, result)
    elif operation == OPTIMIZE_FN_SOLVE_IVP:
        solve_ivp_run(a, q, f, table, result)
    elif operation == OPTIMIZE_FN_MILP:
        _milp(a, q, table, result)  # lane w747a: scipy.optimize.milp on linprog's integer-program body
    elif operation == OPTIMIZE_FN_ODEINT:
        odeint_run(a, q, f, table, result)
    else:
        raise Error("RuntimeError: mojolearn.optimize: unknown operation " + String(operation))


def optimize_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if (na != OPTIMIZE_FN_ADDRESSES or np != OPTIMIZE_FN_INTS or nf != OPTIMIZE_FN_FLOATS
                or not aa or not pp or not ff or not result):
            raise Error("RuntimeError: optimize function entry: the request layout differs")
        optimize_fn_run(operation, aa, pp, ff, result)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
