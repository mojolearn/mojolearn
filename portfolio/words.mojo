# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The portfolio family's typed table "mojolearn.portfolio.v1" (lane nf-portfolio-rsf, 2026-12-01): its operations,
the word layouts each one carries and the count checks, shared word for word by the device table
(portfolio/native.mojo) and the host one (portfolio/host/native.mojo). No GPU import, no Python.

THE TABLE'S OPERATIONS (addresses, integer words, Float64 scalars):

    op  operation        addresses                                          ints      floats
    0   numeric          -                                                  -         -
    1   qp portfolio     mu, cov, lo, hi, target, w_out, rc_out, info_out   PW_LEN    PF_LEN
        (minimum variance, mean-variance, maximum Sharpe ratio: each a quadratic program solved by the optimize
         family's ADMM body, optimize/qp_body.mojo `opt_qp_problem`; portfolio/qp_form.mojo forms it)
    2   risk parity      cov, mu, budget, w_out, rc_out, info_out           RW_LEN    RF_LEN
        (Spinu's convex form by cyclical coordinate descent, portfolio/rp_body.mojo)

Every portfolio of a batch has the same number of assets n; each input has a STRIDE word in elements between
consecutive portfolios, either its per-portfolio size or 0 (one block shared by every portfolio of the batch: one
covariance with many expected-return vectors is the common case). An input a call does not have (no mu, no target)
is never read; the door passes a live address in its place.

Outputs per portfolio: w_out n (the weights), rc_out n (each asset's share of the variance, w_i (Cov w)_i / w'Cov w),
info PI_LEN (status, iterations, expected return, variance, volatility, Sharpe ratio). Every output is written in
full by the column that runs the operation (the door allocates them unfilled).
"""

comptime PF_OP_NUMERIC_MODE = 0
comptime PF_OP_QP = 1
comptime PF_OP_RISK_PARITY = 2
comptime PF_OPERATIONS = 3

comptime PORTFOLIO_NATIVE_ABI_NAME = "mojolearn.portfolio.v1"

#: The most Float64 scalars one operation carries.
comptime PORTFOLIO_NATIVE_MAX_FLOATS = 8

# ------------------------------------------------------------------------------------------------ qp portfolios
comptime PW_N = 0
comptime PW_BATCH = 1
comptime PW_METHOD = 2
comptime PW_HAS_MU = 3
comptime PW_HAS_TARGET = 4
comptime PW_SMU = 5
comptime PW_SCOV = 6
comptime PW_SLO = 7
comptime PW_SHI = 8
comptime PW_STARGET = 9
comptime PW_MAX_ITER = 10
comptime PW_LEN = 11

comptime PF_BUDGET = 0
comptime PF_RISK_AVERSION = 1
comptime PF_RF = 2
comptime PF_EPS_ABS = 3
comptime PF_EPS_REL = 4
comptime PF_LEN = 5

#: The methods of operation 1 (the word PW_METHOD).
comptime PM_MIN_VARIANCE = 0
comptime PM_MEAN_VARIANCE = 1
comptime PM_MAX_SHARPE = 2

# ------------------------------------------------------------------------------------------------ risk parity
comptime RW_N = 0
comptime RW_BATCH = 1
comptime RW_HAS_MU = 2
comptime RW_SCOV = 3
comptime RW_SMU = 4
comptime RW_SB = 5
comptime RW_MAX_ITER = 6
comptime RW_LEN = 7

comptime RF_TOL = 0
comptime RF_RF = 1
comptime RF_LEN = 2

# ------------------------------------------------------------------------------------------------ the info row
#: The info row of one portfolio (float32 words; the status and the iteration count are small integers, exact).
comptime PI_STATUS = 0
comptime PI_ITER = 1
comptime PI_RETURN = 2
comptime PI_VARIANCE = 3
comptime PI_VOLATILITY = 4
comptime PI_SHARPE = 5
comptime PI_LEN = 6

#: The status values: OSQP's (optimize/words.mojo QP_*) for the quadratic programs, the same words for risk parity
#: (1 solved, -2 the iteration limit), and two of the family's own.
comptime PS_SOLVED = 1
comptime PS_MAX_ITER = -2
comptime PS_PRIMAL_INFEASIBLE = -3
comptime PS_DUAL_INFEASIBLE = -4
comptime PS_NON_CONVEX = -7
#: Maximum Sharpe ratio: the homogenizing scale kappa of the solution is not positive (no portfolio with a positive
#: excess return satisfies the constraints at the solver's tolerance).
comptime PS_DEGENERATE = -8
#: A bound pair with lo > hi (or a NaN bound), a covariance diagonal that is not positive (risk parity), or a risk
#: budget that is not positive (risk parity): the portfolio is not solved, its weights are NaN.
comptime PS_INVALID = -9


def portfolio_native_words(op: Int, a: List[Int], p: List[Int], f: List[Float64]) raises:
    """Every operation's address, int and float counts, no null address, and the shape words in range."""
    var na = 0
    var np = 0
    var nf = 0
    if op == PF_OP_QP:
        na = 8
        np = PW_LEN
        nf = PF_LEN
    elif op == PF_OP_RISK_PARITY:
        na = 6
        np = RW_LEN
        nf = RF_LEN
    else:
        raise Error("portfolio native ABI: unknown operation " + String(op))
    if len(a) != na or len(p) != np or len(f) != nf:
        raise Error("portfolio native ABI: operation " + String(op) + " takes " + String(na) + " addresses, "
                    + String(np) + " ints and " + String(nf) + " floats, got " + String(len(a)) + ", "
                    + String(len(p)) + " and " + String(len(f)))
    for i in range(na):  # small-loop(at most eight addresses)
        if a[i] == 0:
            raise Error("portfolio native ABI: null address " + String(i))
    # n and the batch (words 0 and 1 of both operations) are positive and below 2^31
    for i in range(2):  # small-loop(the two shape words)
        if p[i] < 1 or p[i] > 2147483647:
            raise Error("portfolio native ABI: shape word " + String(i) + " out of range: " + String(p[i]))
    for i in range(2, np):  # small-loop(the remaining plan words: flags, strides, counts)
        if p[i] < 0 or p[i] > 2147483647:
            raise Error("portfolio native ABI: plan word " + String(i) + " out of range: " + String(p[i]))
    if op == PF_OP_QP and p[PW_METHOD] > PM_MAX_SHARPE:
        raise Error("portfolio native ABI: unknown method " + String(p[PW_METHOD]))


def pf_words32(p: List[Int]) -> List[Int32]:
    """The plan words as the Int32 words the bodies read (the door and `portfolio_native_words` bound every word
    below 2^31). The device and the host column both convert through this function."""
    var y_out = List[Int32](capacity=len(p))
    for i in range(len(p)):  # small-loop(the operation's plan words)
        y_out.append(Int32(p[i]))
    return y_out^


def pf_floats32(f: List[Float64]) -> List[Float32]:
    """The settings as Float32 words (one conversion per word, the same on both columns)."""
    var y_out = List[Float32](capacity=len(f))
    for i in range(len(f)):  # small-loop(the operation's settings)
        y_out.append(Float32(f[i]))
    return y_out^
