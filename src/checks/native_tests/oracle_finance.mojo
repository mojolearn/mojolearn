# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Lane new-finance's endpoints against their pinned reference fixtures (checks/oracle_fixtures/finance/, written
once, offline, by tools/oracle/gen_finance.py: scikit-learn's covariance estimators and log_likelihood, arch's GARCH
with Student-t innovations, the Rockafellar-Uryasev program by SciPy's HiGHS). The case words and tolerances are
the generator's docstring's.

  COV_FIT     covariance/run.mojo `cov_fit_run` (host x_prep transport), then `cov_mahalanobis_run` and
              `cov_score_run` on X2
  COV_LOGLIK  `cov_loglik_run`
  GARCH_T     sequence/ops_impl.mojo `garch_impl` on the host executor, the ten-word form with DIST
  CVAR        the portfolio table's host column, operation 3 (portfolio/host/native.mojo), long only, sum 1

RUN OWED: the fixtures do not exist until the orchestrator runs the generator (`--write`); until then this check
finds no INDEX and fails, as every oracle check without its files does.

    pixi run mojo run -I . checks/native_tests/oracle_finance.mojo
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from checks.native_tests.oracle_fixture import (
    OracleCase, oracle_read, oracle_index, oracle_check_out, oracle_refused, oracle_answered,
)
from x_prep.prep_classify_prog_run import ClsBorrowed
from covariance.run import cov_fit_run, cov_mahalanobis_run, cov_score_run, cov_loglik_run
from covariance.fn_entry import cov_fn_plan
from sequence.exec import HostExec
from sequence.ops_impl import garch_impl
from portfolio.words import (
    PF_OP_CVAR, CW_N, CW_BATCH, CW_METHOD, CW_T, CW_HAS_MU, CW_HAS_TARGET, CW_MAX_ITER, CW_LEN, CF_BETA, CF_BUDGET,
    CF_EPS_ABS, CF_EPS_REL, CF_LEN, CM_MAX_RETURN, CI_STATUS, CI_RETURN, CI_CVAR, CI_LEN,
)
from portfolio.host.native import portfolio_native_operation as portfolio_host

comptime FINANCE_ORACLE_FILES = 7


def _widen(v: List[Float32], count: Int) -> List[Float64]:
    var out = List[Float64](capacity=count)
    for i in range(count):  # small-loop(over one output slot)
        out.append(Float64(v[i]))
    return out^


def _cov_fit(c: OracleCase) raises -> List[List[Float64]]:
    var n = c.word("N", -1)
    var d = c.word("D", -1)
    var n2 = c.word("N2", 0)
    var x = c.ins[0].words.copy()
    var x2 = c.ins[1].words.copy()
    var kept = 0
    var plan = cov_fn_plan[False]()
    var fitted = cov_fit_run(plan, ClsBorrowed(Int(x.unsafe_ptr()), n * d, 0, 0, 0, 0), n, d, c.word("KIND", 0),
                             c.word("CENTERED", 0) != 0, c.real("SHRINKAGE", 0.0), True, -1, kept)
    var res = List[List[Float64]]()
    res.append(_widen(fitted.covariance, d * d))
    res.append(_widen(fitted.location, d))
    var lam: List[Float64] = [fitted.shrinkage]
    res.append(lam^)
    var dist = List[Float32](length=n2, fill=0.0)
    cov_mahalanobis_run(plan, ClsBorrowed(Int(x2.unsafe_ptr()), n2 * d, 0, 0, 0, 0), n2, d,
                        Int(fitted.location.unsafe_ptr()), Int(fitted.precision.unsafe_ptr()), Int(dist.unsafe_ptr()),
                        -1, kept)
    res.append(_widen(dist, n2))
    var score = cov_score_run(plan, ClsBorrowed(Int(x2.unsafe_ptr()), n2 * d, 0, 0, 0, 0), n2, d,
                              Int(fitted.location.unsafe_ptr()), Int(fitted.precision.unsafe_ptr()),
                              Int(fitted.eigenvalues.unsafe_ptr()), -1, kept)
    var s: List[Float64] = [score]
    res.append(s^)
    # lane native-fix (2026-12-08): the fit named after the score reads its location, precision and eigenvalues by
    # address (its last named use was the score's arguments: the score read freed words, -inf at de88929710)
    _ = len(fitted.eigenvalues)
    _ = len(fitted.precision)
    _ = len(fitted.location)
    _ = len(x)
    _ = len(x2)
    return res^


def _cov_loglik(c: OracleCase) raises -> List[List[Float64]]:
    var d = c.word("D", -1)
    var emp = c.ins[0].words.copy()
    var prec = c.ins[1].words.copy()
    var ll = cov_loglik_run(cov_fn_plan[False](), Int(emp.unsafe_ptr()), Int(prec.unsafe_ptr()), d)
    var res = List[List[Float64]]()
    var v: List[Float64] = [ll]
    res.append(v^)
    _ = len(emp)
    _ = len(prec)
    return res^


def _garch_t(c: OracleCase) raises -> List[List[Float64]]:
    var n = c.word("N", -1)
    var p = c.word("P", 1)
    var o = c.word("O", 0)
    var q = c.word("Q", 1)
    var y = c.ins[0].words.copy()
    var width = 3 + p + o + q
    var params = List[Float32](length=width, fill=0.0)
    var info = List[Float32](length=4, fill=0.0)
    var sigma = List[Float32](length=n, fill=0.0)
    var forecast = List[Float32](length=1, fill=0.0)
    var addresses: List[Int] = [Int(y.unsafe_ptr()), Int(params.unsafe_ptr()), Int(info.unsafe_ptr()),
                                Int(sigma.unsafe_ptr()), Int(forecast.unsafe_ptr())]
    var words: List[Int] = [1, n, 1, p, o, q, c.word("MEAN", 1), -1, -1, c.word("DIST", 1)]
    var ex = HostExec()
    require(garch_impl(ex, addresses, words) == 1, "GARCH result count")
    var res = List[List[Float64]]()
    # mu, alpha, beta; then omega, nu (the generator's two slots); the log-likelihood; the volatility
    var a: List[Float64] = [Float64(params[0]), Float64(params[2]), Float64(params[3])]
    var b: List[Float64] = [Float64(params[1]), Float64(params[width - 1])]
    var ll: List[Float64] = [Float64(info[0])]
    res.append(a^)
    res.append(b^)
    res.append(ll^)
    res.append(_widen(sigma, n))
    _ = len(y)
    _ = len(forecast)
    return res^


def _cvar(c: OracleCase) raises -> List[List[Float64]]:
    var n = c.word("N", -1)
    var T = c.word("T", -1)
    var method = c.word("METHOD", 0)
    var R = c.ins[0].words.copy()
    var mu = c.ins[1].words.copy()
    var lo = List[Float32](length=n, fill=0.0)
    var hi = List[Float32](length=n, fill=1.0)
    var tgt = List[Float32](length=1, fill=Float32(c.real("TARGET", 0.0)))
    var none = List[Float32](length=1, fill=0.0)
    var w = List[Float32](length=n, fill=0.0)
    var info = List[Float32](length=CI_LEN, fill=0.0)
    var p = List[Int](length=CW_LEN, fill=0)
    p[CW_N] = n
    p[CW_BATCH] = 1
    p[CW_METHOD] = method
    p[CW_T] = T
    p[CW_HAS_MU] = 1
    p[CW_HAS_TARGET] = c.word("HAS_TARGET", 0)
    # native-fix2 (2026-12-08): the product's own solver settings (core/schema/functions/portfolio_cvar.json: eps_abs
    # = eps_rel = 1e-4, max_iter 20000). The check asked float32 PDLP for 1e-6, at the floor of float32 iterates (the
    # residuals of T scenario rows carry ~1e-7 relative rounding per word, times the problem's conditioning), and two
    # programs (min_cvar_T100_n5, efficient_return_T250_n8) ran 200000 iterations without the test holding (status
    # -2). The comparison is unchanged: the optimum to 1e-2 relative of HiGHS's, and the status SOLVED; a 1e-4
    # relative KKT gap moves the optimum by ~1e-4 relative, 100 times inside it.
    p[CW_MAX_ITER] = 20000
    var f = List[Float64](length=CF_LEN, fill=0.0)
    f[CF_BETA] = c.real("BETA", 0.95)
    f[CF_BUDGET] = 1.0
    f[CF_EPS_ABS] = 1e-4
    f[CF_EPS_REL] = 1e-4
    var a: List[Int] = [Int(R.unsafe_ptr()), Int(mu.unsafe_ptr()), Int(lo.unsafe_ptr()), Int(hi.unsafe_ptr()),
                        Int(tgt.unsafe_ptr()), Int(none.unsafe_ptr()), Int(none.unsafe_ptr()), Int(w.unsafe_ptr()),
                        Int(info.unsafe_ptr())]
    _ = portfolio_host(PF_OP_CVAR, a, p, f)
    _ = len(a)
    var res = List[List[Float64]]()
    var v: List[Float64] = [Float64(info[CI_RETURN]) if method == CM_MAX_RETURN else Float64(info[CI_CVAR])]
    var st: List[Float64] = [Float64(info[CI_STATUS])]
    res.append(v^)
    res.append(st^)
    _ = len(R)
    _ = len(mu)
    _ = len(lo)
    _ = len(hi)
    _ = len(tgt)
    _ = len(none)
    _ = len(w)
    return res^


def _run(c: OracleCase) raises -> List[List[Float64]]:
    if c.op == "COV_FIT":
        return _cov_fit(c)
    if c.op == "COV_LOGLIK":
        return _cov_loglik(c)
    if c.op == "GARCH_T":
        return _garch_t(c)
    if c.op == "CVAR":
        return _cvar(c)
    raise Error("oracle_finance: unknown operation " + c.op)


def _run_case(c: OracleCase) raises:
    var results = List[List[Float64]]()
    try:
        results = _run(c)
    except e:
        oracle_refused(c, String(e))
        return
    oracle_answered(c)
    for o in range(len(c.outs)):  # small-loop(the case's output slots; an `outslot` is not compared)
        oracle_check_out(c, o, results[o])


def _finance_file(unit: Int) raises:
    var paths = oracle_index("finance")
    var fx = oracle_read(paths[unit], "finance")
    var failures = String("")
    for k in range(len(fx.cases)):  # driver-loop: over one endpoint's cases (each one native fit or solve)
        try:
            _run_case(fx.cases[k])
        except e:
            failures += "\n      " + String(e)
    if failures.byte_length() > 0:
        raise Error(fx.endpoint + " (" + fx.reference + "):" + failures)


def test_finance_oracle() raises:
    var n = len(oracle_index("finance"))
    require(n == FINANCE_ORACLE_FILES, "src/checks/oracle_fixtures/finance/INDEX lists " + String(n) + " files")
    check_cases("finance oracle", n, _finance_file)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
