# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The portfolio family's native checks (lane nf-portfolio-rsf, 2026-12-01) through the table
"mojolearn.portfolio.v1" of this binary's column (portfolio/host/native.mojo on the CPU build; on the GPU build
portfolio/native.mojo, whose words are compared with the host table's bit for bit). `run_checks()` runs them all; the
standalone wrapper is portfolio/checks/portfolio_check.mojo (a module with `main()` cannot be imported, AGENTS.md
part 6).

CLOSED FORMS (each worked in its check's comment; no external oracle):
  * minimum variance, cov = diag(1, 4), long only: w proportional to cov^-1 1 = (1, 1/4), so w = (0.8, 0.2); the
    variance 0.64 + 0.04 * 4 = 0.8, the risk shares (0.8, 0.2).
  * the same with an upper bound 0.7: the bound binds, w = (0.7, 0.3).
  * mean-variance (quadratic utility, delta 1, cov = I, mu = (0.3, 0.1), no bounds): w = mu + lambda 1 with
    1'w = 1, so lambda = 0.3 and w = (0.6, 0.4).
  * mean-variance with a target: cov = diag(1, 4), mu = (0.1, 0.3), target 0.2 binds (the minimum variance return is
    0.14): w1 + w2 = 1 and 0.1 w1 + 0.3 w2 = 0.2 give w = (0.5, 0.5).
  * maximum Sharpe: cov = I, mu = (0.2, 0.1), rf = 0: w proportional to cov^-1 mu, w = (2/3, 1/3), Sharpe sqrt(0.05).
  * maximum Sharpe with every excess return negative, long only: no feasible homogenized point; not solved, NaN.
  * a bound pair lo > hi: status -9, NaN (P1).
  * risk parity, cov = diag(1, 4): x_i^2 cov_ii = 1/2, w proportional to 1 / sigma_i = (1, 1/2), w = (2/3, 1/3),
    the risk shares (1/2, 1/2); budgets (1, 3) on cov = I: x_i = sqrt(b_i), w = (0.366, 0.634), shares (0.25, 0.75).
  * risk parity with a zero variance: status -9 (R5).
  * R2's two forms: the positive roots of x^2 - 1, x^2 - 3x - 1 and x^2 + 3x - 1.
  * the batch invariant: a portfolio solved in a batch writes the words it writes alone.
  * the budget's UPPER bound binding (lane faults r2, 2026-12-07): mean-variance, delta 1, cov = I, mu = (0.9, 0.7),
    no bounds: the unconstrained optimum w = mu sums to 1.6 > 1, so 1'w <= 1 binds: w = mu - lambda 1 with
    lambda = 0.3, w = (0.6, 0.4), and 1'w = 1 to the solver's residual (OSQP's eps_abs + eps_rel max(|Ax|, |z|),
    about 3e-5 here). The case the budget row's u[0] decides (every other QP case sits on l[0]).
  * risk parity after ONE sweep (max_iter 1; R3 returns the last sweep's weights, status PS_MAX_ITER): cov = ((1,
    0.5), (0.5, 4)), budgets (1, 1): R4's start x = (0.5 / 1, 0.5 / 2) = (0.5, 0.25); the sweep's two R2 roots
    (c >= 0 form) x0 = 1 / (0.125 + sqrt(2.015625)) = 0.64736, then x1 = 1 / (c1 + sqrt(c1^2 + 8)) with
    c1 = 0.5 x0: 0.31540; w0 = x0 / (x0 + x1) = 0.6724 (recomputed in float64 in the check). The one output the
    start decides: a start x = b would give w0 = 0.6507.
  * minimum CVaR (operation 3) on both columns: the pair returns (0.1, -0.1), (-0.1, 0.1) twice at beta 0.5 have
    CVaR 0.1 |w_A - w_B|, least 0 at (0.5, 0.5) (checks/native_tests/finance_cvar.mojo); and finance_cvar's 40
    scenarios of a fixed integer recurrence at beta 0.9. On the GPU build the device's words (weights, and the info
    row with its iteration count) must be the host column's.
"""
from std.math import sqrt
from std.memory import bitcast
from checks.native_tests.testsuite_cases import CPU_COLUMN_BUILD, require, assert_same_words
from portfolio.words import (
    PF_OP_QP, PF_OP_RISK_PARITY, PM_MIN_VARIANCE, PM_MEAN_VARIANCE, PM_MAX_SHARPE, PI_STATUS, PI_ITER, PI_RETURN,
    PI_VARIANCE, PI_SHARPE, PI_LEN, PS_SOLVED, PS_INVALID, PS_MAX_ITER,
    PF_OP_CVAR, CW_N, CW_BATCH, CW_METHOD, CW_T, CW_MAX_ITER, CW_LEN, CF_BETA, CF_BUDGET, CF_EPS_ABS, CF_EPS_REL,
    CF_LEN, CM_MIN_CVAR, CI_STATUS, CI_CVAR, CI_LEN,
)
from portfolio.host.native import portfolio_native_operation as host_operation
from portfolio.native import portfolio_native_operation as device_operation
from portfolio.rp_body import pf_rp_update
from portfolio.door_run import pf_qp_ints, pf_qp_floats, pf_rp_ints, pf_rp_floats


def _inf32() -> Float32:
    return bitcast[DType.float32](UInt32(0x7F800000))


def _is_nan(x: Float32) -> Bool:
    return x != x


struct PfOut(Movable):
    var w: List[Float32]
    var rc: List[Float32]
    var info: List[Float32]

    def __init__(out self, batch: Int, n: Int):
        self.w = List[Float32](length=batch * n, fill=Float32(-7))
        self.rc = List[Float32](length=batch * n, fill=Float32(-7))
        self.info = List[Float32](length=batch * PI_LEN, fill=Float32(-7))


struct QpCase(Movable):
    """One call of operation 1: the inputs and their strides."""
    var n: Int
    var batch: Int
    var method: Int
    var mu: List[Float32]
    var cov: List[Float32]
    var lo: List[Float32]
    var hi: List[Float32]
    var target: List[Float32]
    var has_mu: Bool
    var has_t: Bool
    var smu: Int
    var scov: Int
    var budget: Float64
    var aversion: Float64
    var rf: Float64

    def __init__(out self, n: Int, method: Int, var mu: List[Float32], var cov: List[Float32], var lo: List[Float32],
                 var hi: List[Float32]):
        self.n = n
        self.batch = 1
        self.method = method
        self.has_mu = len(mu) > 0
        self.mu = mu^
        if len(self.mu) == 0:
            self.mu.append(Float32(0))
        self.cov = cov^
        self.lo = lo^
        self.hi = hi^
        self.target = [0.0]
        self.has_t = False
        self.smu = 0
        self.scov = 0
        self.budget = 1.0
        self.aversion = 1.0
        self.rf = 0.0


def _qp_on[host: Bool](c: QpCase) raises -> PfOut:
    # the door's plan words (portfolio/door_run.mojo, typed-core-L6 wave 2): the same functions the door calls
    var ints = pf_qp_ints(c.n, c.batch, c.method, c.has_mu, c.has_t, c.smu, c.scov, 0, 0, 0, 10000)
    var floats = pf_qp_floats(c.budget, c.aversion, c.rf, 1e-5, 1e-5)
    var y_out = PfOut(c.batch, c.n)
    var a: List[Int] = [Int(c.mu.unsafe_ptr()), Int(c.cov.unsafe_ptr()), Int(c.lo.unsafe_ptr()),
                        Int(c.hi.unsafe_ptr()), Int(c.target.unsafe_ptr()), Int(y_out.w.unsafe_ptr()),
                        Int(y_out.rc.unsafe_ptr()), Int(y_out.info.unsafe_ptr())]
    comptime if host:
        _ = host_operation(PF_OP_QP, a, ints, floats)
    else:
        _ = device_operation(PF_OP_QP, a, ints, floats)
    return y_out^


def _qp(c: QpCase) raises -> PfOut:
    """Operation 1 on this binary's column; on the GPU build the host table's words must be the device's."""
    comptime if CPU_COLUMN_BUILD:
        return _qp_on[True](c)
    else:
        var dev = _qp_on[False](c)
        var host = _qp_on[True](c)
        assert_same_words[DType.float32](dev.w, host.w, "portfolio weights: device vs host column")
        assert_same_words[DType.float32](dev.rc, host.rc, "portfolio risk shares: device vs host column")
        assert_same_words[DType.float32](dev.info, host.info, "portfolio info: device vs host column")
        return dev^


def _rp_on[host: Bool](n: Int, batch: Int, cov: List[Float32], budgets: List[Float32], sb: Int,
                       max_iter: Int) raises -> PfOut:
    var stub: List[Float32] = [0.0]
    var ints = pf_rp_ints(n, batch, False, 0, 0, sb, max_iter)
    var floats = pf_rp_floats(1e-6, 0.0)
    var y_out = PfOut(batch, n)
    var a: List[Int] = [Int(cov.unsafe_ptr()), Int(stub.unsafe_ptr()), Int(budgets.unsafe_ptr()),
                        Int(y_out.w.unsafe_ptr()), Int(y_out.rc.unsafe_ptr()), Int(y_out.info.unsafe_ptr())]
    comptime if host:
        _ = host_operation(PF_OP_RISK_PARITY, a, ints, floats)
    else:
        _ = device_operation(PF_OP_RISK_PARITY, a, ints, floats)
    _ = stub^
    return y_out^


def _rp(n: Int, batch: Int, cov: List[Float32], budgets: List[Float32], sb: Int, max_iter: Int = 1000) raises -> PfOut:
    comptime if CPU_COLUMN_BUILD:
        return _rp_on[True](n, batch, cov, budgets, sb, max_iter)
    else:
        var dev = _rp_on[False](n, batch, cov, budgets, sb, max_iter)
        var host = _rp_on[True](n, batch, cov, budgets, sb, max_iter)
        assert_same_words[DType.float32](dev.w, host.w, "risk parity weights: device vs host column")
        assert_same_words[DType.float32](dev.rc, host.rc, "risk parity shares: device vs host column")
        assert_same_words[DType.float32](dev.info, host.info, "risk parity info: device vs host column")
        return dev^


def _near(got: Float32, want: Float64, tol: Float64, what: String) raises:
    require(abs(Float64(got) - want) <= tol, what + ": got " + String(got) + ", want " + String(want))


def _solved(r: PfOut, what: String) raises:
    require(Int(r.info[PI_STATUS]) == PS_SOLVED, what + ": status " + String(r.info[PI_STATUS]))


def check_min_variance() raises:
    """cov = diag(1, 4), long only: w = (0.8, 0.2), variance 0.8, shares (0.8, 0.2)."""
    var c = QpCase(2, PM_MIN_VARIANCE, List[Float32](), [1.0, 0.0, 0.0, 4.0], [0.0, 0.0], [1.0, 1.0])
    var r = _qp(c)
    _solved(r, "min variance")
    _near(r.w[0], 0.8, 2e-3, "min variance w0")
    _near(r.w[1], 0.2, 2e-3, "min variance w1")
    _near(r.info[PI_VARIANCE], 0.8, 2e-3, "min variance variance")
    _near(r.rc[0], 0.8, 3e-3, "min variance share 0")
    require(_is_nan(r.info[PI_RETURN]) and _is_nan(r.info[PI_SHARPE]), "min variance without mu: return NaN")


def check_min_variance_box() raises:
    """The same with w <= 0.7: w = (0.7, 0.3)."""
    var c = QpCase(2, PM_MIN_VARIANCE, List[Float32](), [1.0, 0.0, 0.0, 4.0], [0.0, 0.0], [0.7, 0.7])
    var r = _qp(c)
    _solved(r, "min variance box")
    _near(r.w[0], 0.7, 2e-3, "min variance box w0")
    _near(r.w[1], 0.3, 2e-3, "min variance box w1")


def check_mean_variance() raises:
    """delta 1, cov = I, mu = (0.3, 0.1), no bounds: w = (0.6, 0.4); the return 0.22."""
    var inf = _inf32()
    var c = QpCase(2, PM_MEAN_VARIANCE, [0.3, 0.1], [1.0, 0.0, 0.0, 1.0], [-inf, -inf], [inf, inf])
    var r = _qp(c)
    _solved(r, "mean variance")
    _near(r.w[0], 0.6, 2e-3, "mean variance w0")
    _near(r.w[1], 0.4, 2e-3, "mean variance w1")
    _near(r.info[PI_RETURN], 0.22, 1e-3, "mean variance return")


def check_mean_variance_target() raises:
    """cov = diag(1, 4), mu = (0.1, 0.3), target 0.2 (binding): w = (0.5, 0.5)."""
    var c = QpCase(2, PM_MEAN_VARIANCE, [0.1, 0.3], [1.0, 0.0, 0.0, 4.0], [0.0, 0.0], [1.0, 1.0])
    c.target = [0.2]
    c.has_t = True
    var r = _qp(c)
    _solved(r, "mean variance target")
    _near(r.w[0], 0.5, 2e-3, "mean variance target w0")
    _near(r.w[1], 0.5, 2e-3, "mean variance target w1")


def check_max_sharpe() raises:
    """cov = I, mu = (0.2, 0.1), rf = 0, long only: w = (2/3, 1/3), Sharpe sqrt(0.05)."""
    var c = QpCase(2, PM_MAX_SHARPE, [0.2, 0.1], [1.0, 0.0, 0.0, 1.0], [0.0, 0.0], [1.0, 1.0])
    var r = _qp(c)
    _solved(r, "max sharpe")
    _near(r.w[0], 2.0 / 3.0, 3e-3, "max sharpe w0")
    _near(r.w[1], 1.0 / 3.0, 3e-3, "max sharpe w1")
    _near(r.info[PI_SHARPE], 0.22360679774997896, 1e-3, "max sharpe ratio")


def check_max_sharpe_negative() raises:
    """Every excess return negative, long only: not solved, weights NaN."""
    var c = QpCase(2, PM_MAX_SHARPE, [-0.1, -0.2], [1.0, 0.0, 0.0, 1.0], [0.0, 0.0], [1.0, 1.0])
    var r = _qp(c)
    require(Int(r.info[PI_STATUS]) != PS_SOLVED, "max sharpe negative: reported solved")
    require(_is_nan(r.w[0]) and _is_nan(r.w[1]), "max sharpe negative: weights not NaN")


def check_invalid_bounds() raises:
    """P1: lo 0.5 > hi 0.2 on asset 1: status -9, weights NaN."""
    var c = QpCase(2, PM_MIN_VARIANCE, List[Float32](), [1.0, 0.0, 0.0, 4.0], [0.0, 0.5], [1.0, 0.2])
    var r = _qp(c)
    require(Int(r.info[PI_STATUS]) == PS_INVALID, "invalid bounds: status " + String(r.info[PI_STATUS]))
    require(_is_nan(r.w[0]), "invalid bounds: weights not NaN")


def check_risk_parity() raises:
    """cov = diag(1, 4): w = (2/3, 1/3), shares (1/2, 1/2); budgets (1, 3) on cov = I: w = (0.366, 0.634)."""
    var cov: List[Float32] = [1.0, 0.0, 0.0, 4.0]
    var ones: List[Float32] = [1.0, 1.0]
    var r = _rp(2, 1, cov, ones, 0)
    _solved(r, "risk parity")
    _near(r.w[0], 2.0 / 3.0, 1e-4, "risk parity w0")
    _near(r.w[1], 1.0 / 3.0, 1e-4, "risk parity w1")
    _near(r.rc[0], 0.5, 1e-4, "risk parity share 0")
    var eye: List[Float32] = [1.0, 0.0, 0.0, 1.0]
    var bud: List[Float32] = [1.0, 3.0]
    var s = _rp(2, 1, eye, bud, 0)
    _solved(s, "risk budgeting")
    # x = (sqrt(1/4), sqrt(3/4)) = (0.5, 0.8660254), w = x / 1.3660254
    _near(s.w[0], 0.36602540378443865, 1e-4, "risk budgeting w0")
    _near(s.rc[1], 0.75, 1e-4, "risk budgeting share 1")


def check_risk_parity_invalid() raises:
    """R5: a zero variance: status -9."""
    var cov: List[Float32] = [1.0, 0.0, 0.0, 0.0]
    var ones: List[Float32] = [1.0, 1.0]
    var r = _rp(2, 1, cov, ones, 0)
    require(Int(r.info[PI_STATUS]) == PS_INVALID, "risk parity zero variance: status " + String(r.info[PI_STATUS]))


def check_rp_update_forms() raises:
    """R2: x^2 - 1 (c = 0: the first form) is 1; x^2 - 3x - 1 (c = -3) is (3 + sqrt 13) / 2; x^2 + 3x - 1 (c = 3) is
    (sqrt 13 - 3) / 2."""
    _near(pf_rp_update(Float32(0), Float32(1), Float32(1)), 1.0, 1e-6, "R2 c = 0")
    _near(pf_rp_update(Float32(-3), Float32(1), Float32(1)), 3.302775637731995, 1e-5, "R2 c < 0")
    _near(pf_rp_update(Float32(3), Float32(1), Float32(1)), 0.30277563773199456, 1e-6, "R2 c > 0")


def check_batch_invariant() raises:
    """Three expected-return vectors over one covariance (max Sharpe), and three risk budgets (risk parity): row 1
    of each batch is the portfolio solved alone, word for word."""
    var cov: List[Float32] = [0.04, 0.006, 0.001, 0.006, 0.09, 0.002, 0.001, 0.002, 0.0625]
    var c = QpCase(3, PM_MAX_SHARPE, [0.08, 0.12, 0.1, 0.05, 0.15, 0.07, 0.11, 0.09, 0.13], cov.copy(),
                   [0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
    c.batch = 3
    c.smu = 3
    var batch_out = _qp(c)
    var one = QpCase(3, PM_MAX_SHARPE, [0.05, 0.15, 0.07], cov.copy(), [0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
    var r = _qp(one)
    for j in range(3):  # small-loop(three assets)
        require(batch_out.w[3 + j] == r.w[j] or (_is_nan(batch_out.w[3 + j]) and _is_nan(r.w[j])),
                "max sharpe batch row 1 differs from the portfolio alone at asset " + String(j))
    for k in range(PI_LEN):  # small-loop(the info row)
        require(batch_out.info[PI_LEN + k] == r.info[k] or (_is_nan(batch_out.info[PI_LEN + k]) and _is_nan(r.info[k])),
                "max sharpe batch info row 1 differs at word " + String(k))
    var buds: List[Float32] = [1.0, 1.0, 1.0, 1.0, 2.0, 3.0, 3.0, 2.0, 1.0]
    var rb = _rp(3, 3, cov, buds, 3)
    var b1: List[Float32] = [1.0, 2.0, 3.0]
    var r1 = _rp(3, 1, cov, b1, 0)
    for j in range(3):  # small-loop(three assets)
        require(rb.w[3 + j] == r1.w[j], "risk parity batch row 1 differs from the portfolio alone at asset "
                + String(j))


def check_mean_variance_budget_upper() raises:
    """delta 1, cov = I, mu = (0.9, 0.7), no bounds: the unconstrained w = mu sums to 1.6, so the budget row's UPPER
    bound binds: w = (0.6, 0.4), 1'w = 1 (lane faults r2: portfolio/sabotage/qp_budget_cpu.patch raises u[0] to
    1.001, giving w = (0.6005, 0.4005) and 1'w = 1.001, four times the sum's tolerance)."""
    var inf = _inf32()
    var c = QpCase(2, PM_MEAN_VARIANCE, [0.9, 0.7], [1.0, 0.0, 0.0, 1.0], [-inf, -inf], [inf, inf])
    var r = _qp(c)
    _solved(r, "mean variance, budget upper bound")
    _near(r.w[0], 0.6, 2e-3, "mean variance budget upper w0")
    _near(r.w[1], 0.4, 2e-3, "mean variance budget upper w1")
    var total = Float64(r.w[0]) + Float64(r.w[1])
    require(abs(total - 1.0) <= 2.5e-4, "mean variance budget upper: 1'w = " + String(total) + ", want 1")


def _rp_root(c: Float64, cii: Float64, bi: Float64) -> Float64:
    """R2's c >= 0 form in float64: the positive root of cii x^2 + c x - bi."""
    return 2.0 * bi / (c + sqrt(c * c + 4.0 * cii * bi))


def check_risk_parity_one_sweep() raises:
    """max_iter 1: the weights after one sweep from R4's start (module note); the start decides them (lane faults r2:
    portfolio/sabotage/rp_start_cpu.patch starts at x = b, w0 0.6507 against 0.6724)."""
    var cov: List[Float32] = [1.0, 0.5, 0.5, 4.0]
    var ones: List[Float32] = [1.0, 1.0]
    var r = _rp(2, 1, cov, ones, 0, 1)
    require(Int(r.info[PI_STATUS]) == PS_MAX_ITER, "risk parity one sweep: status " + String(r.info[PI_STATUS]))
    require(Int(r.info[PI_ITER]) == 1, "risk parity one sweep: iterations " + String(r.info[PI_ITER]))
    # R4: x_i = b_i / sqrt(cov_ii) with b = (0.5, 0.5); then the sweep, i ascending, Gauss-Seidel (R1)
    var x1 = 0.5 / 2.0
    var x0 = _rp_root(0.5 * x1, 1.0, 0.5)
    x1 = _rp_root(0.5 * x0, 4.0, 0.5)
    _near(r.w[0], x0 / (x0 + x1), 1e-5, "risk parity one sweep w0")
    _near(r.w[1], x1 / (x0 + x1), 1e-5, "risk parity one sweep w1")


struct CvarOut(Movable):
    var w: List[Float32]
    var info: List[Float32]

    def __init__(out self, n: Int):
        self.w = List[Float32](length=n, fill=Float32(-7))
        self.info = List[Float32](length=CI_LEN, fill=Float32(-7))


def _cvar_on[host: Bool](n: Int, T: Int, R: List[Float32], beta: Float64) raises -> CvarOut:
    """Operation 3, one minimum-CVaR portfolio: long only (bounds [0, 1]), budget 1, no expected returns, no target,
    no linear rows; PDLP at eps_abs = eps_rel = 1e-6 (finance_cvar.mojo's settings)."""
    var p = List[Int](length=CW_LEN, fill=0)
    p[CW_N] = n
    p[CW_BATCH] = 1
    p[CW_METHOD] = CM_MIN_CVAR
    p[CW_T] = T
    # audit w1038a: the limit counts steps tried, and the adaptive rule rejects at most about 2.5 K^0.7 of K steps
    # (13,000 at the 200000 this was; the bound is worked in checks/native_tests/finance_cvar.mojo)
    p[CW_MAX_ITER] = 220000
    var f = List[Float64](length=CF_LEN, fill=0.0)
    f[CF_BETA] = beta
    f[CF_BUDGET] = 1.0
    f[CF_EPS_ABS] = 1e-6
    f[CF_EPS_REL] = 1e-6
    var mu = List[Float32](length=n, fill=Float32(0))
    var lo = List[Float32](length=n, fill=Float32(0))
    var hi = List[Float32](length=n, fill=Float32(1))
    var tgt: List[Float32] = [0.0]
    var am: List[Float32] = [0.0]
    var bv: List[Float32] = [0.0]
    var y_out = CvarOut(n)
    var a: List[Int] = [Int(R.unsafe_ptr()), Int(mu.unsafe_ptr()), Int(lo.unsafe_ptr()), Int(hi.unsafe_ptr()),
                        Int(tgt.unsafe_ptr()), Int(am.unsafe_ptr()), Int(bv.unsafe_ptr()), Int(y_out.w.unsafe_ptr()),
                        Int(y_out.info.unsafe_ptr())]
    comptime if host:
        _ = host_operation(PF_OP_CVAR, a, p, f)
    else:
        _ = device_operation(PF_OP_CVAR, a, p, f)
    # the inputs the call read by address stay alive past it (AGENTS.md part 6)
    _ = mu^
    _ = lo^
    _ = hi^
    _ = tgt^
    _ = am^
    _ = bv^
    return y_out^


def _cvar(n: Int, T: Int, R: List[Float32], beta: Float64) raises -> CvarOut:
    """Operation 3 on this binary's column; on the GPU build the host table's words must be the device's (the
    weights and the info row, its iteration count included)."""
    comptime if CPU_COLUMN_BUILD:
        return _cvar_on[True](n, T, R, beta)
    else:
        var dev = _cvar_on[False](n, T, R, beta)
        var host = _cvar_on[True](n, T, R, beta)
        assert_same_words[DType.float32](dev.w, host.w, "CVaR weights: device vs host column")
        assert_same_words[DType.float32](dev.info, host.info, "CVaR info: device vs host column")
        return dev^


def check_cvar_columns() raises:
    """Minimum CVaR on both columns (module note); lane faults r2: portfolio/sabotage/cvar_eps_gpu.patch loosens
    PDLP's eps_abs tenfold on the device only, so the device stops at an earlier termination check than the host."""
    var pair: List[Float32] = [0.1, -0.1, -0.1, 0.1, 0.1, -0.1, -0.1, 0.1]
    var r = _cvar(2, 4, pair, 0.5)
    require(Int(r.info[CI_STATUS]) == PS_SOLVED, "min CVaR pair: status " + String(r.info[CI_STATUS]))
    _near(r.info[CI_CVAR], 0.0, 2e-3, "min CVaR pair CVaR")
    _near(r.w[0], 0.5, 2e-2, "min CVaR pair w0")
    # 40 scenarios of two assets, returns in [-0.05, 0.05] (finance_cvar.mojo test_definition_oracle's recurrence)
    var T = 40
    var R = List[Float32](capacity=2 * T)
    var state = 12345
    for _ in range(2 * T):  # small-loop(over the scenario words)
        state = (state * 1103515245 + 12345) % 2147483648
        R.append(Float32(Float64(state % 1001) / 10000.0 - 0.05))
    var s = _cvar(2, T, R, 0.9)
    require(Int(s.info[CI_STATUS]) == PS_SOLVED, "min CVaR 40 scenarios: status " + String(s.info[CI_STATUS]))
    _ = len(pair)
    _ = len(R)


def run_checks() raises:
    check_min_variance()
    check_min_variance_box()
    check_mean_variance()
    check_mean_variance_target()
    check_max_sharpe()
    check_max_sharpe_negative()
    check_invalid_bounds()
    check_risk_parity()
    check_risk_parity_invalid()
    check_rp_update_forms()
    check_batch_invariant()
    check_mean_variance_budget_upper()
    check_risk_parity_one_sweep()
    check_cvar_columns()
    print("portfolio checks: PASS")
