# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The optimize family's typed table "mojolearn.optimize.v1" (lane nf-lpqp, 2026-12-01): its operations, the word
layouts each one carries and the count checks, shared word for word by the device table (optimize/native.mojo) and
the host one (optimize/host/native.mojo). No GPU import, no Python.

THE TABLE'S OPERATIONS (addresses, integer words, Float64 scalars):

    op  operation   addresses                                         ints        floats
    0   numeric     -                                                 -           -
    1   qp (ADMM)   P, q, A, l, u, x_out, y_out, info_out             QW_LEN      QF_LEN
    2   lp (PDLP)   c, A_ub, b_ub, A_eq, b_eq, lb, ub, x_out,         LW_LEN      LF_LEN
                    dual_out, info_out
    3   lp simplex  the same ten addresses over float64 words         SW_LEN      SF_PRIMAL_LEN
                    (the primal simplex method: optimize/primal_simplex_body.mojo)
    7   lp dual     the same ten addresses over float64 words         SW_LEN      SF_LEN
        simplex     (optimize/dual_simplex_body.mojo)
    8   lp interior the same ten addresses over float64 words         SW_LEN      IF_LEN
        point       (optimize/ipm_body.mojo)
    9   lp integer  the same ten, then integrality (n words)          WW_LEN      GF_LEN
        program     (optimize/milp_body.mojo)
    4   minimize    x0, A, b, x_out, jac_out, info_out                MW_LEN      MF_LEN
                    (a built-in objective family over its data A, b; L-BFGS or Nelder-Mead)
    5   minimize    x0, A, b, x_out, jac_out, info_out, block,        MW_LEN      XF_LEN
                    matrix_out (BFGS, CG, Newton-CG, Powell, TNC, dogleg, trust-ncg, trust-krylov, trust-exact,
                    trust-constr); MW_START: matrix_out is read first
    6   solve_ivp   y0, floats, y_eval_out, record_out, workspace,    IV_LEN      -
                    ints_out (the initial value problems of one program: optimize/ivp_body.mojo; IV_RESUME: the
                    workspace and the ints are read first)

Every problem of a batch has the same shape; each input has a STRIDE word in elements between consecutive problems,
either its per-problem size (one block per problem) or 0 (one block shared by every problem of the batch: one P or A
with many q, l, u is the common parametric case). An input of a problem with no rows of that kind (m = 0) is never
read; the door passes a live address in its place.

Outputs per problem: minimize x_out n, jac_out n, info MI_LEN; qp x_out n, y_out m, info QI_LEN; lp x_out n, dual_out 2 (m_ub + m_eq) (the marginals d fun / d b
of the rows, inequality rows first, then the residuals b - A x of the same rows: scipy's slack and con), info LI_LEN.
Every output is written in full by the column that runs the operation (the door allocates them unfilled).
"""

comptime OPT_OP_NUMERIC_MODE = 0
comptime OPT_OP_QP = 1
comptime OPT_OP_PDLP = 2
comptime OPT_OP_SIMPLEX = 3
comptime OPT_OP_MINIMIZE = 4
comptime OPT_OP_MIN_METHOD = 5  # lane w730: BFGS, CG, Newton-CG, Powell, TNC
comptime OPT_OP_IVP = 6  # lane w741: integrate.solve_ivp's integrations (optimize/ivp_body.mojo)
# lane w747: linprog's dual simplex (optimize/dual_simplex_body.mojo) and interior-point method
# (optimize/ipm_body.mojo): the simplex operation's ten addresses and SW_* ints over float64 words; floats SF_LEN
# (dual simplex) and IF_LEN (interior point)
comptime OPT_OP_DUAL_SIMPLEX = 7
comptime OPT_OP_IPM = 8
# linprog's integer programs (optimize/milp_body.mojo: branch and bound over the dual simplex body): the ten
# addresses, then integrality (n float64 words, one block for every problem of the batch); ints WW_LEN, floats GF_LEN
comptime OPT_OP_MILP = 9
comptime OPT_OPERATIONS = 10

#: The most Float64 scalars one operation carries.
comptime OPTIMIZE_NATIVE_MAX_FLOATS = 16

# ------------------------------------------------------------------------------------------------ qp (ADMM, OSQP)
comptime QW_N = 0
comptime QW_M = 1
comptime QW_BATCH = 2
comptime QW_MAX_ITER = 3
comptime QW_CHECK = 4
comptime QW_SCALING = 5
comptime QW_ADAPT = 6
comptime QW_ADAPT_INTERVAL = 7
comptime QW_SP = 8
comptime QW_SQ = 9
comptime QW_SA = 10
comptime QW_SL = 11
comptime QW_SU = 12
comptime QW_POLISH = 13     # osqp's polish: 1, a solved problem's answer is refined on its active constraints
comptime QW_LEN = 14

comptime QF_RHO = 0
comptime QF_SIGMA = 1
comptime QF_ALPHA = 2
comptime QF_EPS_ABS = 3
comptime QF_EPS_REL = 4
comptime QF_EPS_PINF = 5
comptime QF_EPS_DINF = 6
comptime QF_ADAPT_TOL = 7
comptime QF_LEN = 8

#: The info row of one QP (float32 words; the status and the iteration count are small integers, exact).
comptime QI_STATUS = 0
comptime QI_ITER = 1
comptime QI_OBJ = 2
comptime QI_PRI = 3
comptime QI_DUA = 4
comptime QI_RHO = 5
comptime QI_POLISH = 6      # osqp's status_polish, QP_POLISH_*
comptime QI_LEN = 7
comptime QP_POLISH_FAILED = -1      # the refined point is not better: the unrefined one is answered
comptime QP_POLISH_NONE = 0         # not asked for, or not solved
comptime QP_POLISH_DONE = 1
comptime QP_POLISH_NO_ACTIVE = 2    # no constraint is active: nothing to refine on

#: OSQP's status values (osqp/include/constants.h).
comptime QP_SOLVED = 1
comptime QP_MAX_ITER = -2
comptime QP_PRIMAL_INFEASIBLE = -3
comptime QP_DUAL_INFEASIBLE = -4
comptime QP_NON_CONVEX = -7

# ------------------------------------------------------------------------------------------------ lp (PDLP)
comptime LW_N = 0
comptime LW_MUB = 1
comptime LW_MEQ = 2
comptime LW_BATCH = 3
comptime LW_MAX_ITER = 4
comptime LW_CHECK = 5
comptime LW_SCALING = 6
comptime LW_SC = 7
comptime LW_SAUB = 8
comptime LW_SBUB = 9
comptime LW_SAEQ = 10
comptime LW_SBEQ = 11
comptime LW_SL = 12
comptime LW_SU = 13
comptime LW_LEN = 14

comptime LF_EPS_ABS = 0
comptime LF_EPS_REL = 1
comptime LF_STEP = 2
comptime LF_RESTART_SUFFICIENT = 3
comptime LF_RESTART_NECESSARY = 4
comptime LF_RESTART_ARTIFICIAL = 5
comptime LF_WEIGHT_SMOOTHING = 6
comptime LF_LEN = 7

#: The info row of one LP (both methods): scipy.optimize.linprog's status codes.
comptime LI_STATUS = 0
comptime LI_ITER = 1
comptime LI_FUN = 2
comptime LI_PRI = 3
comptime LI_DUA = 4
comptime LI_GAP = 5
comptime LI_RESTARTS = 6
# lane w747: the solver that ran, written by the body that ran (LP_SOLVER_*): the result's message names it, so a
# method word that reached another body is seen in the answer
comptime LI_SOLVER = 7
comptime LI_LEN = 8

comptime LP_SOLVER_PRIMAL_SIMPLEX = 1
comptime LP_SOLVER_DUAL_SIMPLEX = 2
comptime LP_SOLVER_IPM = 3
comptime LP_SOLVER_PDLP = 4
comptime LP_SOLVER_MILP = 5  # branch and bound over the dual simplex method (LI_RESTARTS: its nodes; LI_DUA: the
                             # dual bound; LI_GAP: the relative gap)

comptime LP_SUCCESS = 0
comptime LP_ITERATION_LIMIT = 1
comptime LP_INFEASIBLE = 2
comptime LP_UNBOUNDED = 3
comptime LP_NUMERICAL = 4

# ------------------------------------------------------------------------------------------------ lp (simplex)
comptime SW_N = 0
comptime SW_MUB = 1
comptime SW_MEQ = 2
comptime SW_BATCH = 3
comptime SW_MAX_ITER = 4      # operations 7 and 9: the limit (at most 2^24) + LP_EDGE_STEP times the edge rule below
comptime SW_SC = 5
comptime SW_SAUB = 6
comptime SW_SBUB = 7
comptime SW_SAEQ = 8
comptime SW_SBEQ = 9
comptime SW_SL = 10
comptime SW_SU = 11
comptime SW_LEN = 12
#: the dual simplex method's edge weights (optimize/dual_simplex_body.mojo D1), read with the pivot limit by its first stage
comptime LP_EDGE_STEP = 1 << 26
comptime LP_EDGE_STEEPEST = 0
comptime LP_EDGE_DANTZIG = 1
comptime LP_EDGE_DEVEX = 2

comptime SF_TOL = 0      # the reduced costs' tolerance and the smallest pivot
comptime SF_PRIMAL = 1   # phase 1's (S3 of optimize/simplex_body.mojo)
comptime SF_LEN = 2
#: the primal simplex method's third float: 0 Bland's rule, 1 the most negative reduced cost (scipy's bland=False)
comptime SF_RULE = 2
comptime SF_PRIMAL_LEN = 3

# lane w747: the interior-point method's settings (HiGHS's three tolerances)
comptime IF_PRIMAL = 0   # primal_feasibility_tolerance
comptime IF_DUAL = 1     # dual_feasibility_tolerance
comptime IF_GAP = 2      # ipm_optimality_tolerance
comptime IF_CROSSOVER = 3  # run_crossover: nonzero, the interior answer is moved to a vertex (HiGHS's default)
comptime IF_LEN = 4

# lane w747: the integer programs' words: the simplex operation's SW_* ints, then the node limit and the deepest
# branching path a problem's workspace holds; its floats SF_TOL, SF_PRIMAL, then the two below
comptime WW_NODES = 12
comptime WW_DEPTH = 13
comptime WW_LEN = 14
comptime GF_REL_GAP = 2  # mip_rel_gap: a node whose bound is within it of the incumbent is not explored
comptime GF_INT_TOL = 3  # how far from an integer a value may be (HiGHS's mip_feasibility_tolerance)
comptime GF_LEN = 4

# ------------------------------------------------------------------------------------------------ minimize
comptime MW_N = 0
comptime MW_M = 1          # the objective's data rows (0 for rosenbrock)
comptime MW_BATCH = 2
comptime MW_METHOD = 3
comptime MW_OBJECTIVE = 4
comptime MW_MAXITER = 5
comptime MW_MAXFEV = 6
comptime MW_MAXCOR = 7
comptime MW_MAXLS = 8
comptime MW_SX0 = 9
comptime MW_SA = 10
comptime MW_SB = 11
# lane nf-leftovers-2 (2026-12-02): SLSQP's linear constraints (optimize/slsqp_body.mojo), the counts of the
# equality and inequality rows of the constraint block (the seventh address; 0 and 0 for the other methods, but for
# Nelder-Mead with the caller's first simplex, lane w795: MW_MINEQ is its n + 1 vertices, a row of n + 1 words each)
comptime MW_MEQ = 12
comptime MW_MINEQ = 13
# lane w641 (T1 of docs/plans/SCIPY_NUMPY_ALIGNMENT_2026-12-21.md): 1 when L-BFGS-B or Nelder-Mead honours the
# problem's bounds, the block's 2 n words (lb, ub) after its (meq + mineq) constraint rows; 0 without bounds (the
# block then a one-word stand-in, never read). SLSQP reads its bounds from the same place whatever this word says.
# MW_MAXFEV is the evaluation cap of every method: Nelder-Mead's maxfev, L-BFGS-B's maxfun.
comptime MW_BOUNDED = 14
#: MW_BOUNDED of a batch whose problems each have bounds of their own: 2 n words a problem, one behind another (L-BFGS-B
#: alone: what shgo's searches from its stars ask, optimize/shgo_fn_run.mojo)
comptime BOUNDED_EACH = 2
# lane w641a: 1 for scipy's options['adaptive'] (Nelder-Mead's coefficients from the dimension,
# optimize/min_body.mojo `_opt_nelder_mead[..., ADAPTIVE]`); 0 for every other problem
comptime MW_ADAPTIVE = 15
#: what a problem's maxiter is above that of the one before it in the batch (0: one maxiter for all): the copies of one
#: problem that answer the point after every iteration (optimize/iterates_run.mojo). Nelder-Mead and operation 5 read it
comptime MW_EACH = 16
comptime MW_LEN = 17

comptime MF_GTOL = 0
comptime MF_FTOL = 1
comptime MF_XATOL = 2
comptime MF_FATOL = 3
comptime MF_ALPHA = 4      # the logistic objective's L2 weight
comptime MF_LEN = 5

comptime MIN_LBFGS = 0
comptime MIN_NELDER_MEAD = 1
comptime MIN_SLSQP = 2  # lane nf-leftovers-2: the constrained method (optimize/slsqp_body.mojo)

#: The built-in objective families (optimize/objective_body.mojo).
comptime OBJ_ROSENBROCK = 0
comptime OBJ_QUADRATIC = 1
comptime OBJ_LEAST_SQUARES = 2
comptime OBJ_LOGISTIC = 3

#: The info row of one minimization: scipy's status, nit, nfev, fun and the gradient's max-norm.
comptime MI_STATUS = 0
comptime MI_ITER = 1
comptime MI_NFEV = 2
comptime MI_FUN = 3
comptime MI_GNORM = 4
comptime MI_LEN = 5

comptime MIN_SUCCESS = 0
comptime MIN_MAXFEV = 1
comptime MIN_MAXITER = 2
comptime MIN_LINE_SEARCH = 3
comptime MIN_INFEASIBLE = 4  # lane nf-leftovers-2: SLSQP stopped with its constraints violated


# ------------------------------------------------------------------------------------------------ minimize, the other
# methods (lane w730: optimize/min_methods_body.mojo; w730a: optimize/trust_body.mojo and trust_constr_body.mojo;
# operation 5). The ints are minimize's MW_* words: MW_METHOD the method below, MW_MAXFEV Powell's maxfev / TNC's
# maxfun, MW_MAXCG (minimize's maxcor slot) TNC's maxCGit, MW_BOUNDED as minimize's (the block's 2 n words), MW_MEQ and
# MW_MINEQ trust-constr's constraint rows (SLSQP's block); the MW_ words no method here reads are 0.
comptime MIN_BFGS = 3
comptime MIN_CG = 4
comptime MIN_NEWTON_CG = 5
comptime MIN_POWELL = 6
comptime MIN_TNC = 7
comptime MIN_DOGLEG = 8
comptime MIN_TRUST_NCG = 9
comptime MIN_TRUST_KRYLOV = 10
comptime MIN_TRUST_EXACT = 11
comptime MIN_TRUST_CONSTR = 12
# lane w787: minimize's words 13 and 14 are the methods without derivatives; they are units of the search family's
# launches (optimize/free_fn_run.mojo), never operation 5's
comptime MIN_COBYLA = 13
comptime MIN_COBYQA = 14

comptime MW_MAXCG = 7
comptime MW_SUBMAX = 7     # trust-exact's subproblem_maxiter (TNC's maxCGit slot)
comptime MW_SCALED = 8     # TNC: 1 when the block holds scale (n words) and offset (n) after its bounds; NaN: scipy's
                           # default of that variable. The block's bounds are then always there
comptime MW_INEXACT = 8    # trust-krylov's inexact (TNC's slot above)
#: minimize's hess= of the three methods whose Hessian scipy may approximate (Newton-CG, trust-ncg, trust-krylov): the method's
#: code + one of these is its kernel whose Hessian products are differences of the gradient (optimize/difference_body.mojo: hess
#: '2-point', '3-point', Newton-CG's 'cs') or those of a matrix kept by BFGS or SR1 (optimize/kept_body.mojo)
comptime MIN_DIFFERENCED = 16
comptime MIN_KEPT = 32
#: the scheme DIFF_* of a differenced kernel; a kept one's: 1 when the block holds init_scale's matrix (the maxfev slot, which
#: those methods do not read)
comptime MW_SCHEME = 6
#: trust-constr: the words of the augmented system's plan behind the block's bounds, and a problem's room for its factor
#: (optimize/trust_system.mojo; 0 and 0 for the other factors), in the maxfev and maxCGit slots, which it does not read
comptime MW_PLAN = 6
comptime MW_ROOM = 7
comptime MW_START = 15    # BFGS, Powell: 1 when matrix_out holds the caller's start (hess_inv0, direc) of every problem

# ---- the settings of a kept Hessian: these words, then the n x n matrix init_scale gives where KF_FORM is 2
comptime KF_SR1 = 0        # 1: the SR1 formula, else BFGS
comptime KF_FORM = 1       # init_scale: 0 'auto', 1 the number KF_SCALE, 2 a matrix
comptime KF_SCALE = 2
comptime KF_DAMP = 3       # BFGS: exception_strategy 'damp_update'
comptime KF_LEAST = 4      # BFGS: min_curvature; SR1: min_denominator
comptime KF_LEN = 5


@always_inline
def opt_plain_method(method: Int) -> Int:
    """The method of an operation 5 code, without what stands for its Hessian."""
    if method > MIN_KEPT:
        return method - MIN_KEPT
    return method - MIN_DIFFERENCED if method > MIN_DIFFERENCED else method


def opt_method_block_words(p: List[Int]) -> Int:
    """The words of operation 5's block: trust-constr's rows and bounds, the bounds, TNC's scale and offset after
    them, a kept Hessian's settings (KF_*); 1 (a stand-in, never read) without any."""
    var n = p[0]
    if p[MW_METHOD] > MIN_KEPT:
        return KF_LEN + (n * n if p[MW_SCHEME] != 0 else 0)
    if p[MW_METHOD] == MIN_TRUST_CONSTR:
        return (p[MW_MEQ] + p[MW_MINEQ]) * (n + 1) + 2 * n + p[MW_PLAN]
    if p[MW_METHOD] == MIN_TNC and p[MW_SCALED] != 0:
        return 4 * n
    return 2 * n if p[MW_BOUNDED] != 0 else 1


comptime XF_GTOL = 0
comptime XF_FTOL = 1
comptime XF_XTOL = 2
comptime XF_XRTOL = 3      # BFGS
comptime XF_ALPHA = 4      # MF_ALPHA: the logistic objective's L2 weight
comptime XF_NORM = 5       # BFGS, CG: the order of the gradient's norm
comptime XF_C1 = 6         # the Wolfe search's two constants (TNC's c2 is its eta)
comptime XF_C2 = 7
comptime XF_EPS = 8        # Newton-CG's eps (0: the pinned step); TNC's relative step of a Hessian product
comptime XF_STEPMX = 9     # TNC
comptime XF_FMIN = 10      # TNC's minfev
comptime XF_RESCALE = 11   # TNC: 10^rescale, the factor of the gradient's norm from 1 that rescales f
comptime XF_RADIUS = 12    # the trust-region methods: the first radius, the largest one, the acceptance ratio
comptime XF_MAX_RADIUS = 13
comptime XF_ETA = 14
comptime XF_LEN = 15
# trust-constr's own (slots no line search reads there)
comptime XF_PENALTY = 6    # initial_constr_penalty
comptime XF_BARRIER = 7    # initial_barrier_parameter
comptime XF_BARRIER_START = 8  # initial_barrier_tolerance
comptime XF_BARRIER_TOL = 9
comptime XF_FACTOR = 10        # factorization_method, TF_*
comptime TF_NORMAL = 0         # 'NormalEquation', and None but for sparse rows: Cholesky's factor of A A'
comptime TF_QR = 1             # 'QRFactorization': the triangle of A' = Q R
comptime TF_SVD = 2            # 'SVDFactorization': the singular values and left vectors of A
comptime TF_AUGMENTED = 3      # 'AugmentedSystem': the factor of [[I, A'], [A, 0]] (optimize/trust_system.mojo)
comptime TF_NONE = 4           # the body's own word: no row, no factor

#: The info row of one problem of these methods (the evaluations of the gradient beside the function's).
comptime XI_STATUS = 0
comptime XI_ITER = 1
comptime XI_NFEV = 2
comptime XI_NJEV = 3
comptime XI_FUN = 4
comptime XI_NHEV = 5       # the trust-region methods and Newton-CG: Hessians formed, or their products
comptime XI_CG = 6         # trust-constr: the conjugate gradients' iterations
comptime XI_OPTIMALITY = 7  # trust-constr: the Lagrangian's gradient, max-norm
comptime XI_VIOLATION = 8  # trust-constr: the largest constraint violation
comptime XI_RADIUS = 9     # trust-constr: the last radius, penalty and barrier parameter
comptime XI_PENALTY = 10
comptime XI_BARRIER = 11
comptime XI_LEN = 12

#: The status words of BFGS, CG, Newton-CG and Powell (opt_run.mojo gives scipy's status and message of each).
comptime MM_SUCCESS = 0
comptime MM_MAXFEV = 1
comptime MM_MAXITER = 2
comptime MM_PRECISION = 3
comptime MM_NAN = 4
comptime MM_CURVATURE = 5  # Newton-CG: the inner conjugate gradients did not converge
comptime MM_OUTSIDE = 6    # Powell: the result is outside the bounds
comptime MM_NO_MODEL = 7   # the trust-region methods: the model predicts no improvement
comptime MM_NOT_PSD = 8    # dogleg: the Hessian has no Cholesky factor

#: trust-constr's status words are scipy's (minimize_trustregion_constr.py TERMINATION_MESSAGES).
comptime TC_MAXITER = 0
comptime TC_GTOL = 1
comptime TC_XTOL = 2
comptime TC_VIOLATED = 4
comptime TC_OUTSIDE = 5    # (no word of scipy's: x0 outside a constraint with keep_feasible, which the entry refuses)
#: the refusal's text, scipy's (_constraints.py PreparedConstraint)
comptime HELD_OUTSIDE = "ValueError: `x0` is infeasible with respect to some inequality constraint with `keep_feasible` set to True."
#: the type words of minimize's linear rows: an equality, an inequality; and what LinearConstraint's keep_feasible makes of them:
#: an inequality held inside at every iterate, and an equality, which is not held so (scipy's) but was asked to be
comptime ROW_EQUAL = Float32(0)
comptime ROW_LEAST = Float32(1)
comptime ROW_LEAST_HELD = Float32(2)
comptime ROW_EQUAL_ASKED = Float32(-1)

#: TNC's status words are scipy's return codes (scipy/optimize/_tnc.py).
comptime TNC_LOCAL = 0
comptime TNC_F = 1
comptime TNC_X = 2
comptime TNC_MAXFUN = 3
comptime TNC_SEARCH = 4
comptime TNC_NO_PROGRESS = 6


#: The most Float32 workspace words one launch holds (256 MiB); a larger batch runs as consecutive ranges.
comptime OPT_WS_WORDS = 64 * 1024 * 1024


#: THE COST RULE OF ONE LARGE LINEAR PROGRAM (lane w996; docs/plans/OPEN_WORK_0.9.2.md E3). The float64 methods of
#: linprog run a problem two ways that write the same words (optimize/dual_simplex_body.mojo's note): a problem whole
#: in one device thread, the batch's problems side by side; or a problem's STAGES one launch each, every device thread
#: on the one problem, the batch's problems one after another (optimize/lp_drive.mojo `LpDrive`). The second pays for its
#: launches: OPT_LP_LAUNCH_WORDS is what one launch costs in the words a single device thread would have worked in
#: the same time. REASONED, NOT MEASURED (to be measured once on the measurement box with neighbouring shapes; it
#: moves no word of any answer, only where the same words are computed): a queued launch costs some tens of
#: microseconds; a device thread works about 10^8 float64 words a second (the integer arithmetic of an Apple GPU is
#: slower, which only lowers the break-even), so a launch is worth a few thousand words: 2^12.
comptime OPT_LP_LAUNCH_WORDS = 4096
#: the launches the stages of one simplex pivot take: the primal's 12, the dual's 16, and of a pivot whose bounds are
#: boxed the 5 stages of the flips, a wait and some of the search's evaluations; a round figure above them
comptime OPT_LP_PIVOT_LAUNCHES = 32
#: the launches of one iteration of 'pdlp' (optimize/pdlp_drive.mojo): four, and a share of a check's
comptime OPT_LP_GRADIENT_LAUNCHES = 5


def opt_lp_spread(op: Int, n: Int, mub: Int, meq: Int, batch: Int) -> Bool:
    """THE COST RULE: whether operation `op` (2 PDLP, 3 primal simplex, 7 dual simplex, 8 interior point, 9 integer
    program) spreads each problem over the device's threads (or, on the host column, over the host's workers). From the call's
    sizes alone, the same answer on every vendor and the host: the words do not depend on it. The rule is a line
    through (m, n), so neighbouring shapes fall on the side their own work puts them on; no size is named in it.
    One iteration of one problem works W words: a dual simplex pivot m n (the pivot row) + 2 m^2 (the entering
    column, B^-1 and its weights); an interior-point iteration m^2 n / 2 (A Theta A', dense at worst) + m^3 / 3 (its
    factor). In one thread a problem, an iteration of the whole batch takes W thread-words of time (the problems run
    side by side). Spread, it takes batch times its launches' cost (the problems run one after another; the work
    itself is divided by the device's threads and is left out): about OPT_LP_PIVOT_LAUNCHES launches a pivot, 15 m +
    40 an interior-point iteration (three launches a column of the factor, twelve a column of the three solves).
    Spread wins when W is above batch times those launches times OPT_LP_LAUNCH_WORDS. A primal simplex pivot works
    the dual's terms (the reduced costs, the entering column, B^-1) over a standard form at least as large (a finite
    upper bound beside a lower one adds a row): the same line, which is a low estimate for it. An iteration of 'pdlp'
    is two products with the m x n matrix, 2 m n words, against OPT_LP_GRADIENT_LAUNCHES launches."""
    var m = mub + meq
    if m < 1:
        return False
    if op == OPT_OP_PDLP:
        return opt_lp_gradient_spread(m * n, batch)
    if op == OPT_OP_IPM:
        return m * m * n // 2 + m * m * m // 3 >= batch * (15 * m + 40) * OPT_LP_LAUNCH_WORDS
    if op == OPT_OP_SIMPLEX or op == OPT_OP_DUAL_SIMPLEX or op == OPT_OP_MILP:
        return m * n + 2 * m * m >= batch * OPT_LP_PIVOT_LAUNCHES * OPT_LP_LAUNCH_WORDS
    return False


def opt_lp_gradient_spread(words: Int, batch: Int) -> Bool:
    """`opt_lp_spread`'s line for 'pdlp': an iteration is two products, each reading the `words` words its matrix is kept in."""
    return 2 * words >= batch * OPT_LP_GRADIENT_LAUNCHES * OPT_LP_LAUNCH_WORDS


def opt_lp_lost(counted: Int, queued: Int) raises:
    """WAS EVERY LAUNCH RUN (the module notes of optimize/lp_drive.mojo and pdlp_drive.mojo): the count a problem's own
    cells kept is the one the host queued."""
    if counted != queued:
        raise Error("RuntimeError: mojolearn.optimize: the GPU ended the work of a linear program before it was done ("
                    + String(counted) + " steps of " + String(queued) + "); no result was returned. Solve it again when "
                    + "fewer GPU jobs are running")


@always_inline
def opt_range(per_problem: Int, batch: Int) -> Int:
    """Problems per launch so one launch's workspace stays within OPT_WS_WORDS (at least one)."""
    return max(1, min(batch, OPT_WS_WORDS // max(per_problem, 1)))


# ---- operation 6 (lane w741, integrate.solve_ivp): the call's ints
comptime IV_N = 0
comptime IV_NT = 1        # the times of t_eval (0: none)
comptime IV_NE = 2        # the events
comptime IV_COUNT = 3     # the initial states of this call
comptime IV_METHOD = 4    # pkpd/codes.mojo PK_METHOD_RK45, _BDF, _RK23, _DOP853 or _RADAU; IVP_METHOD_LSODA
comptime IV_FLOATS = 5    # the words of the call's float block (IC_*, then the parts the next eight words place)
comptime IV_PB = 6        # rtol (n words), atol (n), the pair's tableau (pkpd/ode_bodies.mojo)
comptime IV_FUN = 7       # the plan of f(t, y, *args)
comptime IV_EVENTS = 8    # the plan of the events
comptime IV_ARGS = 9      # args' words
comptime IV_TIMES = 10    # t_eval, as times since t0
comptime IV_SIGNS = 11    # each event's direction
comptime IV_LIMITS = 12   # each event's count that ends the integration (an int's bits; 0: never)
comptime IV_NARGS = 13
comptime IV_FUN_SLOTS = 14     # the words one evaluation of f holds
comptime IV_EVENT_SLOTS = 15   # and one of the events
comptime IV_RECORD = 16   # 1: every accepted step is recorded (t_eval is None)
comptime IV_STEPS = 17    # the most steps one launch takes a state, and the step rows of its record
comptime IV_ROOM = 18     # the event rows of its record
comptime IV_RESUME = 19   # 1: the states go on from the workspace of the last call
comptime IV_JAC_FORM = 20  # the implicit methods' Jacobian (lane w741a): IVJ_*
comptime IV_JAC = 21       # its plan, or its n x n words, a row a component of f
comptime IV_JAC_SLOTS = 22 # the words one evaluation of its plan holds (0 but for IVJ_PROGRAM)
comptime IV_NOTES = 23     # LSODA (lane w787): the words written after the n of a state at t_eval (0, or odeint's infodict)
comptime IV_PAST = 24      # LSODA and VODE for an ode object (lane w813): 1: a step may end past the span, and the workspace
                           # comes back however the call ends, for the next one to go on from
comptime IV_JAC_ARGS = 25  # the numbers of the Jacobian's own program (jac_params; f's but for an ode object)
comptime IV_JAC_NARGS = 26
comptime IV_DENSE = 27     # the words of a step's interpolant behind its row of the record (optimize/dense_steps.mojo); 0: none
comptime IV_CONTROL = 28   # RK45 and DOP853 for an ode object (lane w819): 1: the RK_* words of the step-size control follow the
                           # tableau (pkpd/ode_bodies.mojo)
comptime IV_STOP_ROW = 29  # LSODA for odeint: 1: a step that fails gives the row of the time it went toward the state and the notes there
comptime IV_PAIR = 30      # 1: a start is y0 and the slope there, 2 n words (a differential-algebraic system's: dae/stepper.mojo)
comptime IV_ASKS = 31      # lane w1253: the programs call the library (0: none does): where the states' tapes begin in the float block
comptime IV_ASK_ROWS = 32    # the rows a state's tape has room for (optimize/asked_step_cells.mojo)
comptime IV_ASK_ROOM = 33    # the answer words of one of them
comptime IV_ASK_LAST = 34    # 1: the programs take y before t, and a row's point stands so (odeint)
comptime IV_ASK_POINT = 35   # the words of a row's point: t and y, and what a differential-algebraic system has behind them
comptime IV_ASK_HEAD = 36    # the words before a state's asking scratch that a step changes and the next one reads (its dF/dy')
comptime IV_WIDE = 37        # lane S10: 1: the call is in float64: y0, the float block, the answers and the workspace are 64-bit words
                             # (optimize/ivp_body.mojo `WideStepper`); each place above then counts such words
comptime IV_STRIDE = 38      # lane S2: 0: the states share one float block; else each has its own, this many words apart: its own clock,
                             # times of t_eval, args and tolerances (optimize/shooting_model.mojo). The places above and below are inside a block
# (39 is free)
comptime IV_HYBRID = 40     # lane S5: 1: an event, or a time of event_times, resets the state (optimize/hybrid_body.mojo): IV_NE then
                             # counts the scheduled times as one more event, the last, and a record has two rows an event
comptime IV_RESET = 41       # the plan of the reset program (0: none; an event leaves the state as it is)
comptime IV_RESET_SLOTS = 42 # the words one evaluation of it holds
comptime IV_TIMED = 43       # the scheduled times (0: none), and where they stand, as times since t0, ascending
comptime IV_TIMED_AT = 44
comptime IV_TIMED_ROWS = 45  # 1: the reset program answers a row a scheduled time; 0: one for all of them
comptime IV_RESET_SPARE = 46 # the words a new start takes behind the reset program's (a differential-algebraic system's consistent pair), and of a
                             # call without events the loop's own (optimize/hybrid_call.mojo `resets_laid`)
comptime IV_STEP_ROW = 47    # lane S14a: 1 + the row of the reset program that the end of every accepted step is taken to (0: none)
comptime IV_LEN = 48
#: IV_RESUME of a round after the first (lane w1253): the states go on, and the record is not taken yet
comptime IV_RESUME_ROUND = 2
comptime IVJ_EXACT = 0     # f's own program, differentiated
comptime IVJ_PROGRAM = 1   # a program of (t, y, *args)
comptime IVJ_CONSTANT = 2  # the same matrix everywhere
comptime IVJ_COLUMNS = 3   # IVJ_PROGRAM whose answer is a row a component of y (odeint's col_deriv)
comptime IVJ_GROUPS = 4    # IVJ_EXACT by groups of columns (lane w1354: jac_sparsity; optimize/grouped_jacobian.mojo's words)
#: IV_METHOD's LSODA (optimize/lsoda_body.mojo), beside pkpd/codes.mojo's PK_METHOD_* (2, 3, 5, 6, 7)
comptime IVP_METHOD_LSODA = 8
#: and VODE (optimize/vode_body.mojo, lane w813): scipy.integrate.ode's 'vode' and 'zvode'
comptime IVP_METHOD_VODE = 9
# ---- LSODA's words after the tolerances (where the explicit pairs' tableau stands; optimize/lsoda_table.mojo): 17
# formulas of LT_ROW words, the stability limits of Adams's orders, the constants that turn one method's error into
# the other's, then the call's options
comptime LT_ROW = 16
comptime LT_SM1 = 272
comptime LT_CM1 = 284
comptime LT_CM2 = 296
comptime LT_OPTIONS = 301
comptime LO_MIN_STEP = 0
comptime LO_ADAMS_ORDER = 1  # mxordn, mxords
comptime LO_BDF_ORDER = 2
comptime LO_LBAND = 3        # the Jacobian's band; -1: dense
comptime LO_UBAND = 4
comptime LO_MOST_STEPS = 5   # mxstep; 0: no limit
comptime LO_SCALE = 6        # the larger size of the first two times (the first step's scale)
comptime LO_FIRST_TIME = 7   # how far the first time to answer lies from t0
comptime LO_CRITICAL = 8     # the times of tcrit, then they themselves, as times since t0, ascending
comptime LO_TIMES = 9
# why LSODA could take no step, beside pkpd/ode_bodies.mojo PK_ODE_* (4 to 9)
comptime LSODA_NO_SCALE = 10  # atol is 0 and a component vanished
comptime LSODA_EXCESS = 11    # mxstep steps did not reach the next time
comptime VODE_ERROR_TEST = 12   # VODE: the error test failed seven times, or at the shortest step
comptime VODE_CONVERGENCE = 13  # its corrector ten times, or at the shortest step
# and why an integration with resets ended (lane S5; optimize/hybrid_body.mojo)
comptime HYBRID_CROWDED = 14    # an event happened again at the time of its last reset: its times accumulate
comptime HYBRID_NOT_FINITE = 15 # a reset answered a value that is not finite
comptime HYBRID_NO_START = 16   # no state near a reset's satisfies the algebraic equations (dae/start_body.mojo)
# ---- its float block's head
comptime IC_T0 = 0
comptime IC_DIR = 1         # 1, or -1 for an integration toward smaller times
comptime IC_SPAN = 2        # |tf - t0|
comptime IC_RTOL = 3        # rtol as one number (the implicit methods' Newton tolerance)
comptime IC_MAX_STEP = 4
comptime IC_FIRST_STEP = 5  # 0: the solver chooses
comptime IC_LEN = 6
# ---- one state's ints: what the solver holds between launches and what the caller reads
comptime IN_STATE = 0
comptime IN_FAIL = 1        # why no step could be taken (pkpd/ode_bodies.mojo PK_ODE_*)
comptime IN_STEPS = 2       # the step rows and the event rows of this call's record
comptime IN_HITS = 3
comptime IN_TIMES = 4       # the times of t_eval reached
comptime IN_NFEV = 5
comptime IN_NJEV = 6
comptime IN_NLU = 7
comptime IN_ORDER = 8
comptime IN_EQUAL = 9
comptime IN_LU = 10
comptime IN_LEN = 11
# ---- IN_STATE
comptime IVP_RUNNING = 0
comptime IVP_FINISHED = 1
comptime IVP_EVENT = 2
comptime IVP_FAILED = 3
comptime IVP_FULL = 4       # the record is full: the caller takes it and calls again


# ------------------------------------------------------------------------------------------------ lent arrays
# Lane w922: an operation given an array that lies on the device has OPT_LENT_WORDS more ints behind its own (an ordinary
# call's list has none, so it pays one length test an array). The bodies never read them.
comptime OW_LENT = 0  # bit k: address k of the operation is device memory (an input read, or an answer written, there)
#: twice (the program's args_0 and args_1): where in the plan's words (minimize's A) a lent array's go, its device
#: address, its count (0: none)
#: Operation 6 (lane w922a) binds args alone, over their place at the END of its float block, whose host words stop there:
#: no word of args is made on the host. Its address 4, the workspace, is device memory that the caller holds from one call to
#: the next in every call of a GPU library (nothing of it crosses when a record fills)
comptime OW_BOUND = 1
#: operation 6: the device address of the states' ints, held as the workspace is (0: they go up on IV_RESUME); in the place
#: of the second array's address, whose count is then 0
comptime OW_STATE_INTS = 5
#: operation 4, run again and again with ONE request (optimize/asked_run.mojo's rounds; audit w1252a): bit OW_PLAN_BIT of
#: OW_LENT (past the operation's seven addresses) says the request's own words lie on the device already, sent up once a
#: solve: its ints as the Int32 words the bodies read at the device address in OW_PLAN_INTS, its settings as float32 words
#: at the one in OW_PLAN_FLOATS. The two stand in the places of the bound arrays' addresses, whose counts are then 0 (such
#: a request binds no args: its A is the tapes). With the same bit, the problems' workspace (OW_PLAN_WS) and info rows
#: (OW_PLAN_INFO) are device words of the caller's too, made once a solve, in the places of the bound arrays' places.
#: Operation 6 in rounds (optimize/asked_ivp.mojo) says its ints by the same bit and OW_PLAN_INTS alone (it has six
#: addresses; its OW_STATE_INTS stands where OW_PLAN_FLOATS does)
comptime OW_PLAN_BIT = 7
comptime OW_PLAN_INFO = 1
comptime OW_PLAN_INTS = 2
comptime OW_PLAN_WS = 4
comptime OW_PLAN_FLOATS = 5
comptime OPT_LENT_WORDS = 7


def opt_lent_at(p: List[Int], base: Int, slot: Int) -> Bool:
    """Whether address `slot` of an operation of `base` ints is device memory."""
    return len(p) > base and (p[base + OW_LENT] >> slot) & 1 != 0


def optimize_native_words(op: Int, a: List[Int], p: List[Int], f: List[Float64]) raises:
    """Every operation's address, int and float counts, no null address, and the shape words in range."""
    var na = 0
    var np = 0
    var nf = 0
    if op == OPT_OP_QP:
        na = 8
        np = QW_LEN
        nf = QF_LEN
    elif op == OPT_OP_PDLP:
        na = 10
        np = LW_LEN
        nf = LF_LEN
    elif op == OPT_OP_SIMPLEX:
        na = 10
        np = SW_LEN
        nf = SF_PRIMAL_LEN
    elif op == OPT_OP_DUAL_SIMPLEX:
        na = 10
        np = SW_LEN
        nf = SF_LEN
    elif op == OPT_OP_IPM:
        na = 10
        np = SW_LEN
        nf = IF_LEN
    elif op == OPT_OP_MILP:
        na = 11
        np = WW_LEN
        nf = GF_LEN
        if len(p) >= np and (p[WW_NODES] < 1 or p[WW_DEPTH] < 1 or p[WW_DEPTH] > 16777216):
            raise Error("optimize native ABI: operation 9 needs a node limit and a depth of at least 1")
    elif op == OPT_OP_MINIMIZE:
        na = 7  # lane nf-leftovers-2: the seventh, the constraint block (a stand-in, never read, without SLSQP)
        np = MW_LEN
        nf = MF_LEN
    elif op == OPT_OP_MIN_METHOD:
        na = 8  # lane w730: minimize's seven, then the method's n x n matrix (a stand-in where it has none)
        np = MW_LEN
        nf = XF_LEN
        if len(p) >= np and (p[MW_METHOD] < MIN_BFGS or p[MW_METHOD] > MIN_TRUST_CONSTR):
            var plain = opt_plain_method(p[MW_METHOD])
            # (lane w1432: dogleg and trust-exact with the caller's program of the Hessian, which no formula keeps)
            var given = (plain == MIN_DOGLEG or plain == MIN_TRUST_EXACT) and p[MW_METHOD] < MIN_KEPT
            if plain == p[MW_METHOD] or not (given or plain == MIN_NEWTON_CG or plain == MIN_TRUST_NCG or plain == MIN_TRUST_KRYLOV):
                raise Error("optimize native ABI: operation 5 has no method " + String(p[MW_METHOD]))
    elif op == OPT_OP_IVP:
        na = 6  # y0, the float block, the states at t_eval, the record, the workspace, the states' ints
        np = IV_LEN
    else:
        raise Error("optimize native ABI: unknown operation " + String(op))
    if len(a) != na or (len(p) != np and len(p) != np + OPT_LENT_WORDS) or len(f) != nf:
        raise Error("optimize native ABI: operation " + String(op) + " takes " + String(na) + " addresses, "
                    + String(np) + " ints and " + String(nf) + " floats, got " + String(len(a)) + ", "
                    + String(len(p)) + " and " + String(len(f)))
    for i in range(na):  # small-loop(at most ten addresses)
        if a[i] == 0:
            raise Error("optimize native ABI: null address " + String(i))
    # the first word is n, the batch is at most 2^31 - 1 problems and every dimension is positive or (rows) zero
    if p[0] < 1:
        raise Error("optimize native ABI: n must be at least 1, got " + String(p[0]))
    for i in range(1, 4):  # small-loop(the row counts and the batch)
        if p[i] < 0 or p[i] > 2147483647:
            raise Error("optimize native ABI: shape word " + String(i) + " out of range: " + String(p[i]))
