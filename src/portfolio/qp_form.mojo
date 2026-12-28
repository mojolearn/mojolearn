# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Minimum variance, mean-variance and maximum Sharpe ratio portfolios as quadratic programs (lane nf-portfolio-rsf,
2026-12-01), written ONCE: the device kernel (portfolio/device.mojo, one thread per portfolio) and the host task
(portfolio/host/host.mojo, one task per chunk of portfolios) both call `pf_qp_problem`, which FORMS the quadratic
program of one portfolio in its own scratch and solves it with the optimize family's ADMM body
(optimize/qp_body.mojo `opt_qp_problem`, OSQP's algorithm: the one solver of the tree, never a second copy), then
summarizes the weights (portfolio/stats_body.mojo `pf_stats`).

THE PROGRAMS (n assets, weights w; the bounds lo <= w <= hi and the budget 1'w = budget in every method; an
infinite bound is OSQP's infinite word, optimize/qp_body.mojo Q6):

  minimum variance     minimize 1/2 w'Cov w                    rows: 1'w = budget; lo_i <= w_i <= hi_i
  mean-variance        minimize 1/2 delta w'Cov w - mu'w       (PyPortfolioOpt's max_quadratic_utility, delta the
                                                                risk aversion); the same rows
  mean-variance with   minimize 1/2 w'Cov w                    (PyPortfolioOpt's efficient_return); the same rows
  a target return                                               and mu'w >= target
  maximum Sharpe       minimize 1/2 y'Cov y over (y, kappa)    (Cornuejols and Tutuncu's homogenization, as
                                                                PyPortfolioOpt's max_sharpe): rows
                                                                (mu - rf)'y = 1; 1'y - budget kappa = 0;
                                                                y_i - lo_i kappa >= 0; y_i - hi_i kappa <= 0;
                                                                kappa >= 0; then w = y / kappa

THE PINNED DECISIONS (the family's hazard rows; docs/families/portfolio.md):
  P1 the bounds' admission: a portfolio with lo_i > hi_i, or a NaN bound, is not solved: status PS_INVALID (-9),
     weights NaN (the test `not (lo_i <= hi_i)`, so a NaN fails it).
  P2 an infinite bound in the maximum Sharpe program: its row is FREE (zero coefficients, bounds -+infinity), never
     a coefficient of infinity times kappa. A bound is infinite when |b| >= 1e26 (OSQP_INFTY * MIN_SCALING, the
     test optimize/qp_body.mojo `_is_finite_bound` makes).
  P3 maximum Sharpe: the weights are y / kappa only when kappa > 0 (strict); otherwise status PS_DEGENERATE (-8),
     weights NaN. A solved or iteration-limited program with kappa > 0 keeps the solver's status.
  P4 the solver's status words, schedule and stopping test are optimize's (rows Q1 to Q6 of
     docs/families/optimize.md), with OSQP's defaults for every setting the call does not name.
Every product is `_nd_mul`, every sum an ascending fold from +0.0. Float32 only.
"""
from checks.numerics import _nd_sub, _nd_mul, _nd_div, _nd_nan
from optimize.linalg_body import PF, PI, opt_abs
from optimize.qp_body import opt_qp_problem, opt_qp_scratch
from optimize.words import (
    QW_N, QW_M, QW_BATCH, QW_MAX_ITER, QW_CHECK, QW_SCALING, QW_ADAPT, QW_ADAPT_INTERVAL, QW_LEN,
    QI_STATUS, QI_ITER, QI_LEN, QP_SOLVED, QP_MAX_ITER,
)
from portfolio.words import (
    PW_N, PW_METHOD, PW_HAS_MU, PW_HAS_TARGET, PW_SMU, PW_SCOV, PW_SLO, PW_SHI, PW_STARGET,
    PF_BUDGET, PF_RISK_AVERSION, PF_RF,
    PM_MEAN_VARIANCE, PM_MAX_SHARPE, PI_STATUS, PI_ITER, PI_LEN, PS_DEGENERATE, PS_INVALID,
)
from portfolio.stats_body import pf_cov_at, pf_stats

#: OSQP's infinite bound word (optimize/qp_body.mojo QP_INFTY) and the test of an infinite bound (QP_INFTY_TEST).
comptime PF_QP_INF = Float32(1.0e30)
comptime PF_QP_INF_TEST = Float32(1.0e26)

#: OSQP 0.6's defaults for the settings a portfolio call does not name (optimize/REGISTRATION.md, the door of
#: solve_qp): rho, sigma, alpha, the infeasibility tolerances, the adaptive rho tolerance, the scaling passes, the
#: check and the rho interval.
comptime PF_OSQP_RHO = 0.1
comptime PF_OSQP_SIGMA = 1.0e-6
comptime PF_OSQP_ALPHA = 1.6
comptime PF_OSQP_EPS_INF = 1.0e-4
comptime PF_OSQP_ADAPT_TOL = 5.0
comptime PF_OSQP_SCALING = 10
comptime PF_OSQP_CHECK = 25
comptime PF_OSQP_INTERVAL = 25


@always_inline
def pf_qp_vars(n: Int, method: Int) -> Int:
    """The program's variables: the n weights, and kappa for the maximum Sharpe ratio."""
    return n + 1 if method == PM_MAX_SHARPE else n


@always_inline
def pf_qp_rows(n: Int, method: Int, has_target: Bool) -> Int:
    """The program's constraint rows (see the module docstring)."""
    if method == PM_MAX_SHARPE:
        return 2 * n + 3
    if method == PM_MEAN_VARIANCE and has_target:
        return n + 2
    return n + 1


struct PfQpLayout(ImplicitlyCopyable, Movable):
    """Offsets of one portfolio's scratch (Float32 words): the formed program (P, q, A, l, u), the solver's outputs
    (x, y, its info row), Cov w for the summary, then the solver's own scratch (`opt_qp_scratch`)."""
    var p: Int
    var q: Int
    var a: Int
    var l: Int
    var u: Int
    var x: Int
    var y: Int
    var qi: Int
    var sw: Int
    var qp: Int
    var total: Int

    @always_inline
    def __init__(out self, n: Int, nv: Int, m: Int):
        self.p = 0
        self.q = nv * nv
        self.a = self.q + nv
        self.l = self.a + m * nv
        self.u = self.l + m
        self.x = self.u + m
        self.y = self.x + nv
        self.qi = self.y + m
        self.sw = self.qi + QI_LEN
        self.qp = self.sw + n
        self.total = self.qp + opt_qp_scratch(nv, m)


@always_inline
def pf_qp_scratch(n: Int, method: Int, has_target: Bool) -> Int:
    """Float32 words of one portfolio's scratch."""
    return PfQpLayout(n, pf_qp_vars(n, method), pf_qp_rows(n, method, has_target)).total


def pf_qp_plan(n: Int, method: Int, has_target: Bool, max_iter: Int) -> List[Int]:
    """The optimize table's QP plan words (optimize/words.mojo QW_*) of ONE formed program: its own dimensions, a
    batch of one, every stride 0 (each thread hands the solver its own formed program), OSQP's schedule. The same
    words on both columns: the device uploads them once per call, the host tasks read them in place."""
    var p = List[Int](length=QW_LEN, fill=0)
    p[QW_N] = pf_qp_vars(n, method)
    p[QW_M] = pf_qp_rows(n, method, has_target)
    p[QW_BATCH] = 1
    p[QW_MAX_ITER] = max_iter
    p[QW_CHECK] = PF_OSQP_CHECK
    p[QW_SCALING] = PF_OSQP_SCALING
    p[QW_ADAPT] = 1
    p[QW_ADAPT_INTERVAL] = PF_OSQP_INTERVAL
    return p^


def pf_qp_settings(eps_abs: Float64, eps_rel: Float64) -> List[Float64]:
    """The optimize table's QP settings (optimize/words.mojo QF_* order: rho, sigma, alpha, eps_abs, eps_rel,
    eps_prim_inf, eps_dual_inf, adaptive_rho_tolerance) as Float64; each column converts them once with
    `pf_floats32`."""
    var f: List[Float64] = [PF_OSQP_RHO, PF_OSQP_SIGMA, PF_OSQP_ALPHA, eps_abs, eps_rel, PF_OSQP_EPS_INF,
                            PF_OSQP_EPS_INF, PF_OSQP_ADAPT_TOL]
    return f^


@always_inline
def _finite_bound(v: Float32) -> Bool:
    """P2: a bound below 1e26 in magnitude is finite (a NaN never reaches here: P1 refused it)."""
    return opt_abs(v) < PF_QP_INF_TEST


@always_inline
def _form_rows_box(A: PF, l: PF, u: PF, nv: Int, n: Int, budget: Float32, lo: PF, hi: PF):
    """Rows 0 to n of the minimum variance and mean-variance programs: the budget row and the n bound rows."""
    for j in range(n):  # small-loop(over the assets): the budget row
        A[unsafe_offset=j] = Float32(1)
    l[unsafe_offset=0] = budget
    u[unsafe_offset=0] = budget
    for i in range(n):  # small-loop(over the assets): row 1 + i is w_i
        A[unsafe_offset=(1 + i) * nv + i] = Float32(1)
        l[unsafe_offset=1 + i] = lo[unsafe_offset=i]
        u[unsafe_offset=1 + i] = hi[unsafe_offset=i]


@always_inline
def _form_rows_sharpe(A: PF, l: PF, u: PF, nv: Int, n: Int, budget: Float32, rf: Float32, mu: PF, lo: PF, hi: PF):
    """The 2n + 3 rows of the homogenized maximum Sharpe program over (y, kappa), kappa the column n."""
    for j in range(n):  # small-loop(over the assets): row 0, the excess returns (mu - rf)'y = 1
        A[unsafe_offset=j] = _nd_sub(mu[unsafe_offset=j], rf)
    l[unsafe_offset=0] = Float32(1)
    u[unsafe_offset=0] = Float32(1)
    for j in range(n):  # small-loop(over the assets): row 1, 1'y - budget kappa = 0
        A[unsafe_offset=nv + j] = Float32(1)
    A[unsafe_offset=nv + n] = -budget
    l[unsafe_offset=1] = Float32(0)
    u[unsafe_offset=1] = Float32(0)
    for i in range(n):  # small-loop(over the assets): rows 2 + i (lo) and 2 + n + i (hi), each free when infinite (P2)
        var rl = 2 + i
        var rh = 2 + n + i
        if _finite_bound(lo[unsafe_offset=i]):
            A[unsafe_offset=rl * nv + i] = Float32(1)
            A[unsafe_offset=rl * nv + n] = -lo[unsafe_offset=i]
            l[unsafe_offset=rl] = Float32(0)
            u[unsafe_offset=rl] = PF_QP_INF
        else:
            l[unsafe_offset=rl] = -PF_QP_INF
            u[unsafe_offset=rl] = PF_QP_INF
        if _finite_bound(hi[unsafe_offset=i]):
            A[unsafe_offset=rh * nv + i] = Float32(1)
            A[unsafe_offset=rh * nv + n] = -hi[unsafe_offset=i]
            l[unsafe_offset=rh] = -PF_QP_INF
            u[unsafe_offset=rh] = Float32(0)
        else:
            l[unsafe_offset=rh] = -PF_QP_INF
            u[unsafe_offset=rh] = PF_QP_INF
    var rk = 2 + 2 * n
    A[unsafe_offset=rk * nv + n] = Float32(1)
    l[unsafe_offset=rk] = Float32(0)
    u[unsafe_offset=rk] = PF_QP_INF


@always_inline
def pf_qp_problem(b: Int, mu: PF, cov: PF, lo: PF, hi: PF, tgt: PF, wo: PF, rco: PF, info: PF, pi: PI, pf: PF,
                  qpi: PI, qpf: PF, ws: PF):
    """Portfolio `b` of the batch: its inputs at b times each stride (portfolio/words.mojo), its scratch at `ws`
    (`pf_qp_scratch` words, this portfolio's alone), its outputs w_out[b], rc_out[b] and info[b]. `qpi` / `qpf`
    are the solver's plan words and settings (`pf_qp_plan`, `pf_qp_settings`), the same for every portfolio."""
    var n = Int(pi[unsafe_offset=PW_N])
    var method = Int(pi[unsafe_offset=PW_METHOD])
    var has_mu = Int(pi[unsafe_offset=PW_HAS_MU]) != 0
    var has_t = Int(pi[unsafe_offset=PW_HAS_TARGET]) != 0
    var nv = Int(qpi[unsafe_offset=QW_N])
    var m = Int(qpi[unsafe_offset=QW_M])
    var mub = mu.unsafe_offset(b * Int(pi[unsafe_offset=PW_SMU]))
    var covb = cov.unsafe_offset(b * Int(pi[unsafe_offset=PW_SCOV]))
    var lob = lo.unsafe_offset(b * Int(pi[unsafe_offset=PW_SLO]))
    var hib = hi.unsafe_offset(b * Int(pi[unsafe_offset=PW_SHI]))
    var tb = tgt.unsafe_offset(b * Int(pi[unsafe_offset=PW_STARGET]))
    var wb = wo.unsafe_offset(b * n)
    var rcb = rco.unsafe_offset(b * n)
    var ib = info.unsafe_offset(b * PI_LEN)
    var budget = pf[unsafe_offset=PF_BUDGET]
    var delta = pf[unsafe_offset=PF_RISK_AVERSION]
    var rf = pf[unsafe_offset=PF_RF]
    var lay = PfQpLayout(n, nv, m)
    var nan = _nd_nan()
    # P1: the bounds' admission
    var valid = True
    for i in range(n):  # small-loop(over the assets)
        if not (lob[unsafe_offset=i] <= hib[unsafe_offset=i]):
            valid = False
    if not valid:
        for j in range(n):  # small-loop(over the assets)
            wb[unsafe_offset=j] = nan
        ib[unsafe_offset=PI_STATUS] = Float32(PS_INVALID)
        ib[unsafe_offset=PI_ITER] = Float32(0)
        pf_stats(n, covb, mub, has_mu, rf, wb, rcb, ib, ws.unsafe_offset(lay.sw))
        return
    # the program: P from the covariance's upper triangle (times delta for the quadratic utility), q, A, l, u
    var P = ws.unsafe_offset(lay.p)
    var q = ws.unsafe_offset(lay.q)
    var A = ws.unsafe_offset(lay.a)
    var l = ws.unsafe_offset(lay.l)
    var u = ws.unsafe_offset(lay.u)
    var utility = method == PM_MEAN_VARIANCE and not has_t
    for t in range(nv * nv):  # small-loop(over P's words)
        P[unsafe_offset=t] = Float32(0)
    for j in range(n):  # small-loop(over the assets' rows of P)
        for k in range(n):  # small-loop(over the assets' columns of P)
            var c = pf_cov_at(covb, n, j, k)
            P[unsafe_offset=j * nv + k] = _nd_mul(delta, c) if utility else c
    for j in range(nv):  # small-loop(over q)
        q[unsafe_offset=j] = Float32(0)
    if utility:
        for j in range(n):  # small-loop(over the assets): q = -mu
            q[unsafe_offset=j] = -mub[unsafe_offset=j]
    for t in range(m * nv):  # small-loop(over A's words)
        A[unsafe_offset=t] = Float32(0)
    if method == PM_MAX_SHARPE:
        _form_rows_sharpe(A, l, u, nv, n, budget, rf, mub, lob, hib)
    else:
        _form_rows_box(A, l, u, nv, n, budget, lob, hib)
        if method == PM_MEAN_VARIANCE and has_t:
            var rt = n + 1
            for j in range(n):  # small-loop(over the assets): mu'w >= target
                A[unsafe_offset=rt * nv + j] = mub[unsafe_offset=j]
            l[unsafe_offset=rt] = tb[unsafe_offset=0]
            u[unsafe_offset=rt] = PF_QP_INF
    var x = ws.unsafe_offset(lay.x)
    var qi = ws.unsafe_offset(lay.qi)
    opt_qp_problem(0, P, q, A, l, u, x, ws.unsafe_offset(lay.y), qi, qpi, qpf, ws.unsafe_offset(lay.qp))
    var status = Int(qi[unsafe_offset=QI_STATUS])
    var solved = status == QP_SOLVED or status == QP_MAX_ITER
    if solved and method == PM_MAX_SHARPE:
        var kappa = x[unsafe_offset=n]
        if kappa > Float32(0):  # P3
            for j in range(n):  # small-loop(over the assets): w = y / kappa
                wb[unsafe_offset=j] = _nd_div(x[unsafe_offset=j], kappa)
        else:
            status = PS_DEGENERATE
            for j in range(n):  # small-loop(over the assets)
                wb[unsafe_offset=j] = nan
    elif solved:
        for j in range(n):  # small-loop(over the assets)
            wb[unsafe_offset=j] = x[unsafe_offset=j]
    else:
        for j in range(n):  # small-loop(over the assets)
            wb[unsafe_offset=j] = nan
    ib[unsafe_offset=PI_STATUS] = Float32(status)
    ib[unsafe_offset=PI_ITER] = qi[unsafe_offset=QI_ITER]
    pf_stats(n, covb, mub, has_mu, rf, wb, rcb, ib, ws.unsafe_offset(lay.sw))
