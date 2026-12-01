# SPDX-License-Identifier: Apache-2.0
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
    3   lp simplex  the same ten addresses over float64 words         SW_LEN      SF_LEN
                    (host column only: the device table refuses it)

Every problem of a batch has the same shape; each input has a STRIDE word in elements between consecutive problems,
either its per-problem size (one block per problem) or 0 (one block shared by every problem of the batch: one P or A
with many q, l, u is the common parametric case). An input of a problem with no rows of that kind (m = 0) is never
read; the door passes a live address in its place.

Outputs per problem: qp x_out n, y_out m, info QI_LEN; lp x_out n, dual_out 2 (m_ub + m_eq) (the marginals d fun / d b
of the rows, inequality rows first, then the residuals b - A x of the same rows: scipy's slack and con), info LI_LEN.
Every output is written in full by the column that runs the operation (the door allocates them unfilled).
"""

comptime OPT_OP_NUMERIC_MODE = 0
comptime OPT_OP_QP = 1
comptime OPT_OP_PDLP = 2
comptime OPT_OP_SIMPLEX = 3
comptime OPT_OPERATIONS = 4

comptime OPTIMIZE_NATIVE_ABI_NAME = "mojolearn.optimize.v1"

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
comptime QW_LEN = 13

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
comptime QI_LEN = 6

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
comptime LI_LEN = 7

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
comptime SW_MAX_ITER = 4
comptime SW_SC = 5
comptime SW_SAUB = 6
comptime SW_SBUB = 7
comptime SW_SAEQ = 8
comptime SW_SBEQ = 9
comptime SW_SL = 10
comptime SW_SU = 11
comptime SW_LEN = 12

comptime SF_TOL = 0
comptime SF_LEN = 1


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
        nf = SF_LEN
    else:
        raise Error("optimize native ABI: unknown operation " + String(op))
    if len(a) != na or len(p) != np or len(f) != nf:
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
