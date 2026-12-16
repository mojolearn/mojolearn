# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Returns -> LedoitWolf -> minimum-variance weights, end to end in core (lane new-finance, 2026-12-06): the
documented research path (the RESULT's example) as one native check.

A fixed set of 60 return scenarios of 4 assets (an integer recurrence, no generator) goes through the covariance
family's Ledoit-Wolf fit (covariance/run.mojo, host x_prep transport) and the portfolio table's minimum-variance
program (portfolio/host/native.mojo, operation 1, PM_MIN_VARIANCE) on covariance_. Properties, no stored number:
  * the shrinkage is in [0, 1] and covariance_ = (1 - s) S + s mu I with S the empirical covariance of the same
    fit (EmpiricalCovariance) and mu = trace(S) / 4 (the shrunk form, entry by entry);
  * the weights sum to 1, lie in [0, 1] (long only), and their variance under covariance_ is not above the equal
    weights' (the minimum-variance portfolio's defining property, to the solver's tolerance).

    pixi run mojo run -I . checks/native_tests/finance_pipeline.mojo
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from x_prep.prep_classify_prog_run import ClsBorrowed
from covariance.words import COV_KIND_EMPIRICAL, COV_KIND_LEDOIT_WOLF
from covariance.run import CovFitted, cov_fit_run
from covariance.fn_entry import cov_fn_plan
from portfolio.words import (
    PF_OP_QP, PW_N, PW_BATCH, PW_METHOD, PW_MAX_ITER, PW_LEN, PF_BUDGET, PF_EPS_ABS, PF_EPS_REL, PF_LEN,
    PM_MIN_VARIANCE, PI_STATUS, PI_VARIANCE, PI_LEN, PS_SOLVED,
)
from portfolio.host.native import portfolio_native_operation as host_operation

comptime _T = 60
comptime _N = 4


def _returns() -> List[Float32]:
    var r = List[Float32](capacity=_T * _N)
    var state = 777
    for i in range(_T * _N):  # small-loop(over the scenario words)
        state = (state * 1103515245 + 12345) % 2147483648
        # asset j's scale grows with j: distinct variances, so the minimum-variance weights are not equal
        var scale = 0.01 * Float64(1 + i % _N)
        r.append(Float32((Float64(state % 2001) / 1000.0 - 1.0) * scale))
    return r^


def _fit(x: List[Float32], kind: Int) raises -> CovFitted:
    var kept = 0
    var f = cov_fit_run(cov_fn_plan[False](), ClsBorrowed(Int(x.unsafe_ptr()), _T * _N, 0, 0, 0, 0), _T, _N, kind,
                        False, 0.0, True, -1, kept)
    _ = len(x)
    return f^


def _variance(w: List[Float32], c: List[Float32]) -> Float64:
    var v = 0.0
    for a in range(_N):  # small-loop(over the assets)
        for b in range(_N):  # small-loop(over the assets)
            v += Float64(w[a]) * Float64(c[a * _N + b]) * Float64(w[b])
    return v


def test_returns_to_weights() raises:
    var x = _returns()
    var lw = _fit(x, COV_KIND_LEDOIT_WOLF)
    var emp = _fit(x, COV_KIND_EMPIRICAL)
    var s = lw.shrinkage
    require(s >= 0.0 and s <= 1.0, "Ledoit-Wolf shrinkage " + String(s) + " outside [0, 1]")
    var tr = 0.0
    for a in range(_N):  # small-loop(over the diagonal)
        tr += Float64(emp.covariance[a * _N + a])
    var mu = tr / Float64(_N)
    for a in range(_N):  # small-loop(over the rows)
        for b in range(_N):  # small-loop(over the columns)
            var want = (1.0 - s) * Float64(emp.covariance[a * _N + b]) + (s * mu if a == b else 0.0)
            var got = Float64(lw.covariance[a * _N + b])
            require(abs(got - want) <= 1e-6 + 1e-4 * abs(want), "covariance_[" + String(a) + "," + String(b)
                    + "] " + String(got) + ", the shrunk form " + String(want))
    # the minimum-variance portfolio of covariance_ (portfolio table operation 1)
    var p = List[Int](length=PW_LEN, fill=0)
    p[PW_N] = _N
    p[PW_BATCH] = 1
    p[PW_METHOD] = PM_MIN_VARIANCE
    p[PW_MAX_ITER] = 10000
    var f = List[Float64](length=PF_LEN, fill=0.0)
    f[PF_BUDGET] = 1.0
    f[PF_EPS_ABS] = 1e-6
    f[PF_EPS_REL] = 1e-6
    var mu_v = List[Float32](length=_N, fill=0.0)
    var lo = List[Float32](length=_N, fill=0.0)
    var hi = List[Float32](length=_N, fill=1.0)
    var tgt = List[Float32](length=1, fill=0.0)
    var w = List[Float32](length=_N, fill=-7.0)
    var rc = List[Float32](length=_N, fill=-7.0)
    var info = List[Float32](length=PI_LEN, fill=-7.0)
    var a: List[Int] = [Int(mu_v.unsafe_ptr()), Int(lw.covariance.unsafe_ptr()), Int(lo.unsafe_ptr()),
                        Int(hi.unsafe_ptr()), Int(tgt.unsafe_ptr()), Int(w.unsafe_ptr()), Int(rc.unsafe_ptr()),
                        Int(info.unsafe_ptr())]
    _ = host_operation(PF_OP_QP, a, p, f)
    _ = len(a)
    require(Int(info[PI_STATUS]) == PS_SOLVED, "min_variance status " + String(info[PI_STATUS]))
    var total = 0.0
    for j in range(_N):  # small-loop(over the assets)
        require(w[j] >= -1e-4 and w[j] <= 1.0 + 1e-4, "weight " + String(j) + " " + String(w[j]))
        total += Float64(w[j])
    require(abs(total - 1.0) <= 1e-4, "weights sum " + String(total))
    var eq = List[Float32](length=_N, fill=Float32(1.0 / Float64(_N)))
    var v_min = _variance(w, lw.covariance)
    require(v_min <= _variance(eq, lw.covariance) * (1.0 + 1e-4),
            "min_variance variance " + String(v_min) + " above the equal weights'")
    _ = len(mu_v)
    _ = len(lo)
    _ = len(hi)
    _ = len(tgt)
    _ = len(rc)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
