# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The Cox model and the survival metrics' host code (lane survival-2, 2026-11-29; survival/cox.mojo,
survival/metrics.mojo, core/tails64.mojo) against hand-computed values.

Cox, times [1, 2, 3], every event, x [1, 0, 2] (mean 1, std 1: standardized s = [0, -1, 1]). At beta = 0 the risk sets
(time descending) are {2}, {0, 2} and {1, 0, 2}: loglik = -log 6, gradient = (0 - 0) + (-1 - 0) + (1 - 1) = -1, Hessian
= -(2/3 + 1 + 0) = -5/3. Ties, times [1, 1, 2], every event, at beta = 0: Breslow -2 log 3, Efron -log 3 - log 2.
Pairs, times [1, 2, 3], every event: risks [3, 2, 1] give 3 concordant pairs, [1, 2, 3] 3 discordant, [1, 1, 1] 3 tied.
A censoring at the time of an event is comparable (times [1, 1], events [1, 0]): one pair, tied_time 1.
Censoring estimate, times [1, 2, 3, 4], events [1, 0, 1, 0]: G = 1, 2/3, 2/3, 0.
Tails: chi2_sf(x, 2) = exp(-x / 2); normal_sf2(1.959963984540054) = 0.05.
"""
from std.math import exp, log
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from survival.common import F64P, I32P
from core.tails64 import chi2_sf, normal_sf2, log_gamma
from survival.cox import CoxData, HostCoxSteps, CoxStep, COX_EFRON, COX_BRESLOW, column_moments, cox_prepare
from survival.metrics import pair_counts, censoring_estimate, PC_CONCORDANT, PC_DISCORDANT, PC_TIED_RISK
from survival.metrics import PC_TIED_TIME, PC_DENOMINATOR


def _near(a: Float64, b: Float64, tol: Float64) -> Bool:
    return abs(a - b) <= tol * max(1.0, abs(b))


def _p(values: List[Float64]) -> F64P:
    return F64P(unsafe_from_address=Int(values.unsafe_ptr()))


def _data(x: List[Float64], t: List[Float64]) -> CoxData:
    var n = len(t)
    var e = List[Float64](length=n, fill=1.0)
    var w = List[Float64](length=n, fill=1.0)
    var ent = List[Float64](length=1, fill=0.0)
    var codes = List[Int32](length=n, fill=Int32(0))
    var moments = column_moments(_p(x), n, 1)
    var d = cox_prepare(_p(x), _p(t), _p(e), _p(w), I32P(unsafe_from_address=Int(codes.unsafe_ptr())), False,
                        _p(ent), False, n, 1, 1, moments[0].copy(), moments[1].copy())
    _ = len(e)
    _ = len(w)
    _ = len(ent)
    _ = len(codes)
    return d^


def test_tails() raises:
    # the references are the correctly rounded words (mpmath), not the build's std.math exp: on the Linux CPU column
    # that oracle missed by more than the 1e-13 asked while the product's word was right (Mac probe 0.22313016014843)
    var c3 = chi2_sf(3.0, 2)
    require(_near(c3, 0.22313016014842982, 1e-13), "chi2_sf(3, 2) = exp(-3/2): " + String(c3))
    var c05 = chi2_sf(0.5, 2)
    require(_near(c05, 0.7788007830714049, 1e-13), "chi2_sf(1/2, 2) (the series branch): " + String(c05))
    require(_near(normal_sf2(1.959963984540054), 0.05, 1e-12), "the normal two-sided tail at z(0.975)")
    require(_near(log_gamma(5.0), 3.1780538303479458, 1e-13), "log Gamma(5) = log 24: " + String(log_gamma(5.0)))
    require(_near(log_gamma(0.5), 0.5723649429247001, 1e-13), "log Gamma(1/2) = log sqrt(pi): " + String(log_gamma(0.5)))


def test_cox_step_at_zero() raises:
    var x: List[Float64] = [1.0, 0.0, 2.0]
    var t: List[Float64] = [1.0, 2.0, 3.0]
    var d = _data(x, t)
    require(_near(d.std[0], 1.0, 1e-15) and _near(d.mean[0], 1.0, 1e-15), "mean 1, std 1")
    var steps = HostCoxSteps(d^)
    var beta = List[Float64](length=1, fill=0.0)
    var step = steps.evaluate(beta, COX_EFRON)
    require(_near(step.loglik, -log(6.0), 1e-14), "loglik -log 6, got " + String(step.loglik))
    require(_near(step.grad[0], -1.0, 1e-14), "gradient -1, got " + String(step.grad[0]))
    require(_near(step.hess[0], -5.0 / 3.0, 1e-14), "Hessian -5/3, got " + String(step.hess[0]))


def test_cox_ties() raises:
    var x: List[Float64] = [1.0, 0.0, 2.0]
    var t: List[Float64] = [1.0, 1.0, 2.0]
    var steps = HostCoxSteps(_data(x, t))
    var zero = List[Float64](length=1, fill=0.0)
    require(_near(steps.evaluate(zero, COX_BRESLOW).loglik, -2.0 * log(3.0), 1e-14), "Breslow -2 log 3")
    require(_near(steps.evaluate(zero, COX_EFRON).loglik, -log(3.0) - log(2.0), 1e-14), "Efron -log 3 - log 2")


def test_cox_large_tie_group() raises:
    """Lane ref-gaps-1: a tie group of 400 events (above COX_TIE_SPLIT: its Efron terms split one per row and
    scanned) among 600 rows, the other 200 at distinct times 2 .. 201. At beta = 0 the loglik is -log(600!) (the
    tie group's risk sets shrink 600, 599, ..., 201; the others are 200, ..., 1); gradient and Hessian against a
    float64 restatement of the Efron sums over the standardized covariate."""
    var n = 600
    var x = List[Float64](length=n, fill=0.0)
    var t = List[Float64](length=n, fill=1.0)
    for i in range(n):  # small-loop(fixture)
        x[i] = Float64(i % 7) - 2.5
        if i >= 400:
            t[i] = Float64(i - 398)
    var d = _data(x, t)
    var mean = d.mean[0]
    var std = d.std[0]
    var steps = HostCoxSteps(d^)
    require(steps.split, "a 400-event tie group selects the split form")
    var zero = List[Float64](length=1, fill=0.0)
    var step = steps.evaluate(zero, COX_EFRON)
    var want_ll = 0.0
    var want_g = 0.0
    var want_h = 0.0
    var times = List[Float64]()
    times.append(1.0)
    for k in range(2, 202):  # small-loop(fixture: the distinct event times)
        times.append(Float64(k))
    for ti in range(len(times)):  # small-loop(fixture: every event time)
        var tt = times[ti]
        var r0 = 0.0
        var r1 = 0.0
        var r2 = 0.0
        var g1 = 0.0
        var g2 = 0.0
        var cnt = 0
        for i in range(n):  # small-loop(fixture rows)
            var s = (x[i] - mean) / std
            if t[i] >= tt:
                r0 += 1.0
                r1 += s
                r2 += s * s
            if t[i] == tt:
                g1 += s
                g2 += s * s
                cnt += 1
        want_g += g1
        for l in range(cnt):  # small-loop(fixture: Efron's terms)
            var phi = Float64(l) / Float64(cnt)
            var d0 = r0 - phi * Float64(cnt)
            var d1 = r1 - phi * g1
            var d2 = r2 - phi * g2
            want_ll -= log(d0)
            want_g -= d1 / d0
            want_h -= d2 / d0 - (d1 / d0) * (d1 / d0)
    var log_fact = 0.0
    for j in range(1, n + 1):  # small-loop(fixture)
        log_fact += log(Float64(j))
    require(_near(want_ll, -log_fact, 1e-12), "restatement loglik -log 600!")
    require(_near(step.loglik, -log_fact, 1e-11), "loglik " + String(step.loglik) + " vs " + String(-log_fact))
    require(_near(step.grad[0], want_g, 1e-10), "gradient " + String(step.grad[0]) + " vs " + String(want_g))
    require(_near(step.hess[0], want_h, 1e-10), "Hessian " + String(step.hess[0]) + " vs " + String(want_h))
    var bres = steps.evaluate(zero, COX_BRESLOW)
    require(bres.loglik < step.loglik, "Breslow (the plain group body) below Efron on a large tie")


def test_pairs() raises:
    var t: List[Float64] = [1.0, 2.0, 3.0]
    var e: List[Float64] = [1.0, 1.0, 1.0]
    var r1: List[Float64] = [3.0, 2.0, 1.0]
    var r2: List[Float64] = [1.0, 2.0, 3.0]
    var r3: List[Float64] = [1.0, 1.0, 1.0]
    var a = pair_counts(_p(t), _p(e), _p(r1), _p(r1), False, 3, 0.0)
    require(a.values[PC_CONCORDANT] == 3.0 and a.cindex() == 1.0, "3 concordant")
    var b = pair_counts(_p(t), _p(e), _p(r2), _p(r2), False, 3, 0.0)
    require(b.values[PC_DISCORDANT] == 3.0 and b.cindex() == 0.0, "3 discordant")
    var c = pair_counts(_p(t), _p(e), _p(r3), _p(r3), False, 3, 1e-8)
    require(c.values[PC_TIED_RISK] == 3.0 and c.cindex() == 0.5, "3 tied")
    var tt: List[Float64] = [1.0, 1.0]
    var ee: List[Float64] = [1.0, 0.0]
    var rr: List[Float64] = [2.0, 1.0]
    var s = pair_counts(_p(tt), _p(ee), _p(rr), _p(rr), False, 2, 0.0)
    require(s.values[PC_DENOMINATOR] == 1.0 and s.values[PC_TIED_TIME] == 1.0, "a censoring at an event's time")
    # _p carries an address: each input stays alive past the calls that read it
    _ = t^
    _ = e^
    _ = r1^
    _ = r2^
    _ = r3^
    _ = tt^
    _ = ee^
    _ = rr^


def test_censoring_estimate() raises:
    var t: List[Float64] = [1.0, 2.0, 3.0, 4.0]
    var e: List[Float64] = [1.0, 0.0, 1.0, 0.0]
    var g = censoring_estimate(_p(t), _p(e), 4)
    require(g.at(0.5) == 1.0 and g.at(1.0) == 1.0, "G = 1 before the first censoring")
    require(_near(g.at(2.0), 2.0 / 3.0, 1e-15) and _near(g.at(3.5), 2.0 / 3.0, 1e-15), "G = 2/3")
    require(g.at(4.0) == 0.0, "G = 0 at the last censoring")
    _ = t^
    _ = e^


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
