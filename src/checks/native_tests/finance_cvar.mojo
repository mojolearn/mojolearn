# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The minimum-CVaR portfolios (lane new-finance, 2026-12-06; portfolio/cvar_body.mojo through the portfolio table's
host column, operation 3, and the function entry portfolio/cvar_fn_entry.mojo). TESTS COMPARE THE ACHIEVED TAIL
LOSS AND THE CONSTRAINTS, never the weights alone (equivalent portfolios can differ in their weights).

  * closed forms on two perfectly negatively correlated assets (scenario returns (0.1, -0.1), (-0.1, 0.1) twice; at
    beta = 0.5 the CVaR of w is 0.1 |w_A - w_B|): min_cvar 0; efficient_risk(target 0.02, mu (0.02, 0.01)) return
    0.016 at CVaR 0.02; efficient_return(target 0.017) CVaR 0.04 (the derivations: capi/tests/
    function_conformance_new_finance.json);
  * an independent oracle on random scenarios of two assets: the CVaR of w = (a, 1 - a) computed from its DEFINITION
    (the mean of the worst ceil((1 - beta) T) losses, the losses sorted here) on a grid of 2001 values of a; the
    solver's portfolio has a CVaR (by the same definition) within the grid's resolution and the solver's tolerance
    of the grid's least, and its reported CVaR agrees with the definition's;
  * a batch (an efficient frontier: several targets in one call): the CVaR does not decrease as the return target
    rises, and every residual is at the solver's tolerance;
  * the bounds, the linear rows and market_neutral hold (residuals), and a bound pair lo > hi answers PS_INVALID.

    pixi run mojo run -I . checks/native_tests/finance_cvar.mojo
"""
from std.math import ceil
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from portfolio.words import (
    PF_OP_CVAR, CW_N, CW_BATCH, CW_METHOD, CW_T, CW_HAS_MU, CW_HAS_TARGET, CW_K, CW_SR, CW_SMU, CW_SLO, CW_SHI,
    CW_STARGET, CW_SA, CW_SB, CW_MAX_ITER, CW_LEN, CF_BETA, CF_BUDGET, CF_EPS_ABS, CF_EPS_REL, CF_LEN, CM_MIN_CVAR,
    CM_MAX_RETURN, CI_STATUS, CI_RETURN, CI_CVAR, CI_VAR, CI_BUDGET_RES, CI_BOUND_RES, CI_TARGET_RES, CI_LINEAR_RES, CI_LEN,
    PS_SOLVED, PS_INVALID,
)
from portfolio.host.native import portfolio_native_operation as host_operation


struct CvarCase(Movable):
    var n: Int
    var T: Int
    var k: Int
    var R: List[Float32]
    var mu: List[Float32]
    var lo: List[Float32]
    var hi: List[Float32]
    var target: List[Float32]
    var A: List[Float32]
    var b: List[Float32]
    var batch: Int
    var method: Int
    var beta: Float64
    var budget: Float64

    def __init__(out self, n: Int, T: Int, var R: List[Float32]):
        self.n = n
        self.T = T
        self.k = 0
        self.R = R^
        self.mu = List[Float32](length=n, fill=0.0)
        self.lo = List[Float32](length=n, fill=0.0)
        self.hi = List[Float32](length=n, fill=1.0)
        self.target = List[Float32](length=1, fill=0.0)
        self.A = List[Float32](length=1, fill=0.0)
        self.b = List[Float32](length=1, fill=0.0)
        self.batch = 1
        self.method = CM_MIN_CVAR
        self.beta = 0.5
        self.budget = 1.0


def _run(c: CvarCase, has_mu: Bool, has_target: Bool, mut w: List[Float32], mut info: List[Float32]) raises:
    var p = List[Int](length=CW_LEN, fill=0)
    p[CW_N] = c.n
    p[CW_BATCH] = c.batch
    p[CW_METHOD] = c.method
    p[CW_T] = c.T
    p[CW_HAS_MU] = 1 if has_mu else 0
    p[CW_HAS_TARGET] = 1 if has_target else 0
    p[CW_K] = c.k
    p[CW_STARGET] = 1 if c.batch > 1 else 0   # a batch: one target per portfolio, everything else shared
    # audit w1038a: the limit counts steps TRIED (optimize/lp_body.mojo R3). PDLP's rule rejects at most about
    # 2.5 K^0.7 of K steps (each rejection shrinks the step by 1 - (k + 1)^-0.3, each acceptance grows it by at most
    # 1 + (k + 1)^-0.6, and the step never falls below 0.19 / ||K||): 13,000 at the 200000 this was, so 220000
    p[CW_MAX_ITER] = 220000
    var f = List[Float64](length=CF_LEN, fill=0.0)
    f[CF_BETA] = c.beta
    f[CF_BUDGET] = c.budget
    f[CF_EPS_ABS] = 1e-6
    f[CF_EPS_REL] = 1e-6
    var a: List[Int] = [Int(c.R.unsafe_ptr()), Int(c.mu.unsafe_ptr()), Int(c.lo.unsafe_ptr()), Int(c.hi.unsafe_ptr()),
                        Int(c.target.unsafe_ptr()), Int(c.A.unsafe_ptr()), Int(c.b.unsafe_ptr()), Int(w.unsafe_ptr()),
                        Int(info.unsafe_ptr())]
    _ = host_operation(PF_OP_CVAR, a, p, f)
    _ = len(a)


def _pair_returns() -> List[Float32]:
    var r: List[Float32] = [0.1, -0.1, -0.1, 0.1, 0.1, -0.1, -0.1, 0.1]
    return r^


def _close(got: Float64, want: Float64, tol: Float64, what: String) raises:
    require(abs(got - want) <= tol, what + ": got " + String(got) + ", want " + String(want) + " within " + String(tol))


def _residuals_ok(info: List[Float32], at: Int, tol: Float64, what: String) raises:
    var row = at * CI_LEN
    require(Int(info[row + CI_STATUS]) == PS_SOLVED, what + ": status " + String(info[row + CI_STATUS]))
    _close(Float64(info[row + CI_BUDGET_RES]), 0.0, tol, what + " budget residual")
    _close(Float64(info[row + CI_BOUND_RES]), 0.0, tol, what + " bound residual")
    _close(Float64(info[row + CI_TARGET_RES]), 0.0, tol, what + " target residual")
    _close(Float64(info[row + CI_LINEAR_RES]), 0.0, tol, what + " linear residual")


def test_closed_forms() raises:
    var c = CvarCase(2, 4, _pair_returns())
    var w = List[Float32](length=2, fill=-7.0)
    var info = List[Float32](length=CI_LEN, fill=-7.0)
    _run(c, False, False, w, info)
    _residuals_ok(info, 0, 1e-3, "min_cvar")
    _close(Float64(info[CI_CVAR]), 0.0, 2e-3, "min_cvar CVaR")
    c.mu = [0.02, 0.01]
    c.method = CM_MAX_RETURN
    c.target = [0.02]
    _run(c, True, True, w, info)
    _residuals_ok(info, 0, 2e-3, "efficient_risk")
    _close(Float64(info[CI_RETURN]), 0.016, 5e-4, "efficient_risk return")
    _close(Float64(info[CI_CVAR]), 0.02, 2e-3, "efficient_risk CVaR")
    c.method = CM_MIN_CVAR
    c.target = [0.017]
    _run(c, True, True, w, info)
    _residuals_ok(info, 0, 5e-4, "efficient_return")
    _close(Float64(info[CI_CVAR]), 0.04, 2e-3, "efficient_return CVaR")


def _definition_cvar(R: List[Float32], T: Int, a: Float64, beta: Float64) raises -> Float64:
    """The CVaR of w = (a, 1 - a) by its definition: the mean of the worst ceil((1 - beta) T) losses (T (1 - beta)
    an integer in the cases here, where the definition and the Rockafellar-Uryasev value agree)."""
    var losses = List[Float64](capacity=T)
    for t in range(T):  # small-loop(over the scenarios)
        losses.append(-(a * Float64(R[2 * t]) + (1.0 - a) * Float64(R[2 * t + 1])))
    var m = Int(ceil((1.0 - beta) * Float64(T) - 1e-9))
    var taken = List[Bool](length=T, fill=False)
    var s = 0.0
    for _ in range(m):  # small-loop(the worst m losses, by repeated selection: m is small)
        var at = -1
        for t in range(T):  # small-loop(over the scenarios)
            if not taken[t] and (at < 0 or losses[t] > losses[at]):
                at = t
        taken[at] = True
        s += losses[at]
    return s / Float64(m)


def test_definition_oracle() raises:
    # 40 scenarios of two assets from a fixed integer recurrence (no generator needed): returns in [-0.05, 0.05]
    var T = 40
    var R = List[Float32](capacity=2 * T)
    var state = 12345
    for _ in range(2 * T):  # small-loop(over the scenario words)
        state = (state * 1103515245 + 12345) % 2147483648
        R.append(Float32(Float64(state % 1001) / 10000.0 - 0.05))
    var beta = 0.9  # (1 - beta) T = 4 scenarios: an integer
    var best = 1.0e300
    for i in range(2001):  # small-loop(the grid of a in [0, 1])
        best = min(best, _definition_cvar(R, T, Float64(i) / 2000.0, beta))
    var c = CvarCase(2, T, R.copy())
    c.beta = beta
    var w = List[Float32](length=2, fill=-7.0)
    var info = List[Float32](length=CI_LEN, fill=-7.0)
    _run(c, False, False, w, info)
    _residuals_ok(info, 0, 1e-3, "definition oracle")
    var achieved = _definition_cvar(R, T, Float64(w[0]), beta)
    # the grid's resolution (0.0005 in a, returns below 0.05: 2.5e-5 in CVaR) and the solver's tolerance
    require(achieved <= best + 1e-3, "achieved CVaR " + String(achieved) + " above the grid's least " + String(best))
    _close(Float64(info[CI_CVAR]), achieved, 1e-3, "reported CVaR against the definition")
    # audit-new-finance: the reported VaR and CVaR are those OF THE RETURNED WEIGHTS by the definition (never the
    # program's alpha): VaR the ceil(beta T) = 36th smallest of the 40 losses, i.e. the 5th largest (selected here
    # independently, float64); the CVaR then agrees with the definition at the returned weights to float32 rounding
    var losses = List[Float64](capacity=T)
    for t in range(T):  # small-loop(over the scenarios)
        losses.append(-(Float64(w[0]) * Float64(R[2 * t]) + Float64(w[1]) * Float64(R[2 * t + 1])))
    var picked = List[Bool](length=T, fill=False)
    var fifth = 0.0
    for _ in range(5):  # small-loop(the five largest losses, by repeated selection)
        var at = -1
        for t in range(T):  # small-loop(over the scenarios)
            if not picked[t] and (at < 0 or losses[t] > losses[at]):
                at = t
        picked[at] = True
        fifth = losses[at]
    _close(Float64(info[CI_VAR]), fifth, 1e-5, "reported VaR: the ceil(beta T)-th loss of the returned weights")
    var at_w = 0.0
    for t in range(T):  # small-loop(over the scenarios)
        at_w += max(0.0, losses[t] - fifth)
    _close(Float64(info[CI_CVAR]), fifth + at_w / ((1.0 - beta) * Float64(T)), 1e-5,
           "reported CVaR: the definition at the returned weights")
    _ = len(R)


def test_frontier_batch() raises:
    var c = CvarCase(2, 4, _pair_returns())
    c.mu = [0.02, 0.01]
    c.batch = 4
    c.target = [0.0155, 0.016, 0.017, 0.018]
    var w = List[Float32](length=8, fill=-7.0)
    var info = List[Float32](length=4 * CI_LEN, fill=-7.0)
    _run(c, True, True, w, info)
    var last = -1.0
    for b in range(4):  # small-loop(over the frontier's portfolios)
        _residuals_ok(info, b, 1e-3, "frontier " + String(b))
        var cv = Float64(info[b * CI_LEN + CI_CVAR])
        require(cv >= last - 1e-3, "frontier CVaR decreased at target " + String(b))
        last = cv
    # the last target needs w_A >= 0.8: CVaR 0.1 (2 * 0.8 - 1) = 0.06
    _close(Float64(info[3 * CI_LEN + CI_CVAR]), 0.06, 2e-3, "frontier CVaR at target 0.018")


def test_constraints() raises:
    var c = CvarCase(2, 4, _pair_returns())
    # a linear row w_A <= 0.3 moves the minimum off (0.5, 0.5): CVaR 0.1 |2 * 0.3 - 1| = 0.04
    c.k = 1
    c.A = [1.0, 0.0]
    c.b = [0.3]
    var w = List[Float32](length=2, fill=-7.0)
    var info = List[Float32](length=CI_LEN, fill=-7.0)
    _run(c, False, False, w, info)
    _residuals_ok(info, 0, 1e-3, "linear row")
    _close(Float64(info[CI_CVAR]), 0.04, 2e-3, "linear row CVaR")
    # market neutral (sum 0) with bounds [-1, 1]: w = (0, 0) makes every loss 0; the least CVaR is 0
    var m = CvarCase(2, 4, _pair_returns())
    m.budget = 0.0
    m.lo = [-1.0, -1.0]
    _run(m, False, False, w, info)
    _residuals_ok(info, 0, 1e-3, "market neutral")
    _close(Float64(info[CI_CVAR]), 0.0, 2e-3, "market neutral CVaR")
    # a bound pair lo > hi admits no portfolio
    var bad = CvarCase(2, 4, _pair_returns())
    bad.lo = [0.8, 0.0]
    bad.hi = [0.2, 1.0]
    _run(bad, False, False, w, info)
    require(Int(info[CI_STATUS]) == PS_INVALID, "lo > hi: status " + String(info[CI_STATUS]))
    require(w[0] != w[0], "lo > hi: the weights are NaN")


def test_unreachable_target_not_solved() raises:
    """audit-new-finance: a return target no long-only portfolio reaches (0.05 > max mu = 0.02) has no feasible point;
    PDLP certifies nothing then, so the table must NOT report it solved (the entry, portfolio/cvar_fn_entry.mojo,
    refuses every portfolio whose status is not PS_SOLVED: no approximate answer)."""
    var c = CvarCase(2, 4, _pair_returns())
    c.mu = [0.02, 0.01]
    c.target = [0.05]
    var w = List[Float32](length=2, fill=-7.0)
    var info = List[Float32](length=CI_LEN, fill=-7.0)
    _run(c, True, True, w, info)
    require(Int(info[CI_STATUS]) != PS_SOLVED, "an unreachable target reported solved")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
