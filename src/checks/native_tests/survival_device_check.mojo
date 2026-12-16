# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# fast-check: compile only: its device words must be the host column's, bit for bit
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The Cox model and the survival metrics through RUN (lane survival-3, 2026-11-29; survival/run.mojo,
survival/survival_device.mojo): the host column on the CPU build; on the GPU build the device column too, whose words
must equal the host column's bit for bit (every output word of every request).

    Cox fits with every option at once (two strata, weights, four clusters with the robust variance, left truncation,
        an elastic-net penalty, Efron and Breslow ties) on a seeded fixture of 600 subjects with tied tenths: every
        output word, device against host; a prediction of each kind, device against host
    left truncation, by hand: times [1, 2, 3], every event, x [1, 0, 2] (standardized [0, -1, 1]), entry
        [0, 0, 1.5]: the risk sets are {0, 1}, {1, 2}, {2}, so at beta = 0 loglik = -2 log 2, gradient
        (0 + 1/2) + (-1 - 0) + 0 = -1/2, Hessian -(1/4 + 1) = -5/4
    left truncation at zero entries is the untruncated fit, word for word (every entry is before every time)
    the rank-count form against the check's own pairwise walk (scikit-survival's comparability and tie rules) on 300
        subjects with tied times and tied risks, for tied_tol 0 and 0.05 (a tolerance wider than the risks' grid):
        every count equal
    the metrics (Harrell in both forms, Uno with tau, the AUC with one risk column and with one per time, the Brier
        scores and their integral), device against host
"""
from std.math import exp, log
from std.memory import bitcast
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import CPU_COLUMN_BUILD, require, assert_same_words
from survival.common import F64P, I32P
from survival.cox import (
    CoxData, HostCoxSteps, COX_EFRON, COX_BRESLOW, column_moments, cox_prepare, COX_PARTIAL_HAZARD,
    COX_LOG_PARTIAL_HAZARD, COX_CUMULATIVE_HAZARD, COX_SURVIVAL_FUNCTION, COX_MEDIAN, COX_PERCENTILE,
    COX_EXPECTATION,
)
from survival.metrics import (
    pair_counts, PC_CONCORDANT, PC_DISCORDANT, PC_TIED_RISK, PC_TIED_TIME, PC_NUMERATOR, PC_DENOMINATOR,
)
from survival.run import (
    Words, CoxFitRequest, CoxPredictRequest, MetricRequest, run_host, RUN_PAIRS, RUN_AUC, RUN_BRIER, COX_OUT_WORDS,
    COX_OUT_TIMES, COX_OUT_CONVERGED,
)
from survival.survival_device import run_device


def _p(values: List[Float64]) -> F64P:
    return F64P(unsafe_from_address=Int(values.unsafe_ptr()))


def _a(values: List[Float64]) -> Int:
    return Int(values.unsafe_ptr())


def _near(a: Float64, b: Float64, tol: Float64) -> Bool:
    return abs(a - b) <= tol * max(1.0, abs(b))


struct _Lcg(Movable):
    """The check's own seeded stream (a 64-bit LCG): the same words on every box."""
    var s: UInt64

    def __init__(out self, seed: UInt64):
        self.s = seed

    def next(mut self) -> Float64:
        self.s = self.s * UInt64(6364136223846793005) + UInt64(1442695040888963407)
        return Float64(Int(self.s >> 11)) / 9007199254740992.0


struct _Fixture(Movable):
    var n: Int
    var p: Int
    var x: List[Float64]
    var t: List[Float64]
    var e: List[Float64]
    var w: List[Float64]
    var ent: List[Float64]
    var strata: List[Int32]
    var cluster: List[Int32]

    def __init__(out self, n: Int, seed: UInt64):
        var g = _Lcg(seed)
        self.n = n
        self.p = 3
        self.x = List[Float64](length=n * 3, fill=0.0)
        self.t = List[Float64](length=n, fill=0.0)
        self.e = List[Float64](length=n, fill=0.0)
        self.w = List[Float64](length=n, fill=0.0)
        self.ent = List[Float64](length=n, fill=0.0)
        self.strata = List[Int32](length=n, fill=Int32(0))
        self.cluster = List[Int32](length=n, fill=Int32(0))
        for i in range(n):  # small-loop: the check's fixture rows
            var a = Float64(Int((2.0 * g.next() - 1.0) * 1000.0)) / 1000.0
            self.x[i * 3] = a
            self.x[i * 3 + 1] = Float64(Int((0.5 * a + g.next() - 0.5) * 1000.0)) / 1000.0
            self.x[i * 3 + 2] = 1.0 if g.next() > 0.5 else 0.0
            var u = g.next()
            self.t[i] = Float64(Int((0.1 + 9.9 * u * exp(-0.5 * a)) * 10.0) + 1) / 10.0
            self.e[i] = 1.0 if g.next() > 0.33 else 0.0
            self.w[i] = Float64(Int((0.5 + 1.5 * g.next()) * 100.0)) / 100.0
            self.ent[i] = Float64(Int(self.t[i] * 3.0)) / 10.0 if i % 2 == 0 else 0.0
            self.strata[i] = Int32(i % 2)
            self.cluster[i] = Int32(i % 4)


struct _FitOut(Movable):
    var mean: List[Float64]
    var std: List[Float64]
    var beta: List[Float64]
    var grad: List[Float64]
    var hess: List[Float64]
    var variance: List[Float64]
    var times: List[Float64]
    var hazard: List[Float64]
    var cum: List[Float64]
    var surv: List[Float64]
    var scalars: List[Float64]

    def __init__(out self, n: Int, p: Int, k: Int):
        self.mean = List[Float64](length=p, fill=0.0)
        self.std = List[Float64](length=p, fill=0.0)
        self.beta = List[Float64](length=p, fill=0.0)
        self.grad = List[Float64](length=p, fill=0.0)
        self.hess = List[Float64](length=p * p, fill=0.0)
        self.variance = List[Float64](length=p * p, fill=0.0)
        self.times = List[Float64](length=n, fill=0.0)
        self.hazard = List[Float64](length=n * k, fill=0.0)
        self.cum = List[Float64](length=n * k, fill=0.0)
        self.surv = List[Float64](length=n * k, fill=0.0)
        self.scalars = List[Float64](length=COX_OUT_WORDS, fill=0.0)


def _fit(f: _Fixture, strata: Bool, cluster: Bool, entry: Bool, ties: Int, penalty: Float64, device: Bool,
         zero_entry: Bool = False) raises -> _FitOut:
    var n = f.n
    var p = f.p
    var k = 2 if strata else 1
    var out = _FitOut(n, p, k)
    var beta0 = List[Float64](length=p, fill=0.0)
    var pen = List[Float64](length=p, fill=penalty)
    var zeros = List[Float64](length=n, fill=0.0)
    var r = CoxFitRequest()
    r.n = n
    r.p = p
    r.k = k
    r.has_strata = strata
    r.ties = ties
    r.x = _a(f.x)
    r.t = _a(f.t)
    r.e = _a(f.e)
    r.w = _a(f.w)
    r.codes = Int(f.strata.unsafe_ptr())
    r.has_cluster = cluster
    r.cluster = Int(f.cluster.unsafe_ptr())
    r.n_clusters = 4
    r.robust = cluster
    r.has_entry = entry
    r.entry = _a(zeros) if zero_entry else _a(f.ent)
    r.beta0 = _a(beta0)
    r.pen = _a(pen)
    r.l1_ratio = 0.5 if penalty > 0.0 else 0.0
    r.out_mean = _a(out.mean)
    r.out_std = _a(out.std)
    r.out_beta = _a(out.beta)
    r.out_grad = _a(out.grad)
    r.out_hess = _a(out.hess)
    r.out_variance = _a(out.variance)
    r.out_times = _a(out.times)
    r.out_hazard = _a(out.hazard)
    r.out_cumulative = _a(out.cum)
    r.out_survival = _a(out.surv)
    r.out_scalars = _a(out.scalars)
    var words = r.write()
    if device:
        # A runtime `if` still instantiates run_device's kernels; the host build has no GPU target
        # ("target 'unknown' is not supported"), so the device call exists only off the host column.
        comptime if CPU_COLUMN_BUILD:
            raise Error("survival check: the device column is not built on the host column")
        else:
            run_device(words.address(), words.count())
    else:
        run_host(words.address(), words.count())
    _ = words^
    _ = len(beta0)
    _ = len(pen)
    _ = len(zeros)
    return out^


def _same_fit(a: _FitOut, b: _FitOut, what: String) raises:
    assert_same_words[DType.float64](a.mean, b.mean, what + ": mean")
    assert_same_words[DType.float64](a.std, b.std, what + ": std")
    assert_same_words[DType.float64](a.beta, b.beta, what + ": beta")
    assert_same_words[DType.float64](a.grad, b.grad, what + ": gradient")
    assert_same_words[DType.float64](a.hess, b.hess, what + ": Hessian")
    assert_same_words[DType.float64](a.variance, b.variance, what + ": variance")
    assert_same_words[DType.float64](a.scalars, b.scalars, what + ": loglik, null, concordance, events, iterations")
    var u = Int(a.scalars[COX_OUT_TIMES])
    var k = len(a.hazard) // len(a.times)
    var ha = List[Float64](length=u * k, fill=0.0)
    var hb = List[Float64](length=u * k, fill=0.0)
    var ca = List[Float64](length=u * k, fill=0.0)
    var cb = List[Float64](length=u * k, fill=0.0)
    var sa = List[Float64](length=u * k, fill=0.0)
    var sb = List[Float64](length=u * k, fill=0.0)
    for c in range(u * k):  # small-loop: the baseline's cells
        ha[c] = a.hazard[c]
        hb[c] = b.hazard[c]
        ca[c] = a.cum[c]
        cb[c] = b.cum[c]
        sa[c] = a.surv[c]
        sb[c] = b.surv[c]
    assert_same_words[DType.float64](ha, hb, what + ": baseline hazard")
    assert_same_words[DType.float64](ca, cb, what + ": cumulative hazard")
    assert_same_words[DType.float64](sa, sb, what + ": baseline survival")


def test_cox_fit_columns() raises:
    var f = _Fixture(600, 20261129)
    for which in range(4):  # small-loop: the check's option sets
        var strata = which >= 1
        var cluster = which >= 2
        var entry = which == 3 or which == 1
        var ties = COX_BRESLOW if which == 2 else COX_EFRON
        var penalty = 0.05 if which == 2 else 0.0
        var host = _fit(f, strata, cluster, entry, ties, penalty, False)
        require(host.scalars[COX_OUT_CONVERGED] == 1.0, "the host fit converges, case " + String(which))
        comptime if not CPU_COLUMN_BUILD:
            var dev = _fit(f, strata, cluster, entry, ties, penalty, True)
            _same_fit(dev, host, "device vs host column, case " + String(which))


def test_entry_zero_is_untruncated() raises:
    var f = _Fixture(300, 7)
    var plain = _fit(f, True, False, False, COX_EFRON, 0.0, False)
    var zero = _fit(f, True, False, True, COX_EFRON, 0.0, False, True)
    _same_fit(zero, plain, "entry 0 vs no entry")


def test_entry_by_hand() raises:
    var x: List[Float64] = [1.0, 0.0, 2.0]
    var t: List[Float64] = [1.0, 2.0, 3.0]
    var ent: List[Float64] = [0.0, 0.0, 1.5]
    var e = List[Float64](length=3, fill=1.0)
    var w = List[Float64](length=3, fill=1.0)
    var codes = List[Int32](length=3, fill=Int32(0))
    var moments = column_moments(_p(x), 3, 1)
    var d = cox_prepare(_p(x), _p(t), _p(e), _p(w), I32P(unsafe_from_address=Int(codes.unsafe_ptr())), False,
                        _p(ent), True, 3, 1, 1, moments[0].copy(), moments[1].copy())
    var steps = HostCoxSteps(d^)
    var zero = List[Float64](length=1, fill=0.0)
    var step = steps.evaluate(zero, COX_EFRON)
    require(_near(step.loglik, -2.0 * log(2.0), 1e-14), "loglik -2 log 2, got " + String(step.loglik))
    require(_near(step.grad[0], -0.5, 1e-14), "gradient -1/2, got " + String(step.grad[0]))
    require(_near(step.hess[0], -1.25, 1e-14), "Hessian -5/4, got " + String(step.hess[0]))
    _ = len(e)
    _ = len(w)
    _ = len(codes)
    _ = len(x)
    _ = len(t)
    _ = len(ent)


def _walk(t: List[Float64], e: List[Float64], r: List[Float64], tol: Float64) -> List[Float64]:
    """The check's own pairwise walk: scikit-survival's comparability, |d| <= tol tied, d > 0 concordant."""
    var n = len(t)
    var out = List[Float64](length=6, fill=0.0)
    for i in range(n):  # small-loop: the oracle's subjects
        if e[i] == 0.0:
            continue
        var conc = 0
        var disc = 0
        var tied = 0
        var same = 0
        for j in range(n):  # small-loop: the oracle's partners
            if not (t[j] > t[i] or (t[j] == t[i] and e[j] == 0.0)):
                continue
            if t[j] == t[i]:
                same += 1
            var dd = r[i] - r[j]
            if abs(dd) <= tol:
                tied += 1
            elif dd > 0.0:
                conc += 1
            else:
                disc += 1
        out[PC_CONCORDANT] += Float64(conc)
        out[PC_DISCORDANT] += Float64(disc)
        out[PC_TIED_RISK] += Float64(tied)
        out[PC_TIED_TIME] += Float64(same)
    return out^


def test_rank_counts_against_pairs() raises:
    var g = _Lcg(99)
    var n = 300
    var t = List[Float64](length=n, fill=0.0)
    var e = List[Float64](length=n, fill=0.0)
    var r = List[Float64](length=n, fill=0.0)
    var w = List[Float64](length=n, fill=0.0)
    for i in range(n):  # small-loop: the check's subjects
        t[i] = Float64(Int(g.next() * 40.0)) / 4.0
        e[i] = 1.0 if g.next() > 0.4 else 0.0
        r[i] = Float64(Int(g.next() * 50.0)) / 25.0 - 1.0
        w[i] = Float64(Int((0.5 + g.next()) * 8.0)) / 8.0
    var tols: List[Float64] = [0.0, 0.05]
    for ti in range(len(tols)):  # small-loop: the two tie rules
        var tol = tols[ti]
        var want = _walk(t, e, r, tol)
        var got = pair_counts(_p(t), _p(e), _p(r), _p(w), True, n, tol)
        require(got.values[PC_CONCORDANT] == want[PC_CONCORDANT], "concordant, tol " + String(tol))
        require(got.values[PC_DISCORDANT] == want[PC_DISCORDANT], "discordant, tol " + String(tol))
        require(got.values[PC_TIED_RISK] == want[PC_TIED_RISK], "tied in risk, tol " + String(tol))
        require(got.values[PC_TIED_TIME] == want[PC_TIED_TIME], "tied in time, tol " + String(tol))
        require(got.values[PC_DENOMINATOR] > 0.0 and got.values[PC_NUMERATOR] <= got.values[PC_DENOMINATOR],
                "a weighted C in [0, 1]")
    # (lane cxc-checks, 2026-12-11) the last pair_counts reads the four lists through _p's addresses: named after it,
    # or they are freed at their last named use, its argument list (AGENTS.md part 6)
    _ = t^
    _ = e^
    _ = r^
    _ = w^


def _metric(op: Int, f: _Fixture, ntr: Int, risk: List[Float64], cols: Int, times: List[Float64], negate: Bool,
            weighted: Bool, tol: Float64, device: Bool) raises -> List[Float64]:
    var n = f.n - ntr
    var tt = List[Float64](length=n, fill=0.0)
    var te = List[Float64](length=n, fill=0.0)
    for i in range(n):  # small-loop: the test rows
        tt[i] = f.t[ntr + i]
        te[i] = f.e[ntr + i]
    var out = List[Float64](length=8 + len(times), fill=0.0)
    var scalar = List[Float64](length=1, fill=0.0)
    var q = MetricRequest(op)
    q.n = n
    q.t = _a(tt)
    q.e = _a(te)
    q.risk = _a(risk)
    q.cols = cols
    q.negate = negate
    q.tol = tol
    q.weighted = weighted
    q.ntr = ntr
    q.train_t = _a(f.t)
    q.train_e = _a(f.e)
    q.has_tau = weighted
    q.tau = 6.0
    q.nt = len(times)
    q.times = _a(times)
    q.out = _a(out)
    q.out_scalar = _a(scalar)
    var words = q.write()
    if device:
        # A runtime `if` still instantiates run_device's kernels; the host build has no GPU target
        # ("target 'unknown' is not supported"), so the device call exists only off the host column.
        comptime if CPU_COLUMN_BUILD:
            raise Error("survival check: the device column is not built on the host column")
        else:
            run_device(words.address(), words.count())
    else:
        run_host(words.address(), words.count())
    out.append(scalar[0])
    _ = words^
    _ = len(tt)
    _ = len(te)
    return out^


def test_metric_columns() raises:
    var f = _Fixture(600, 31)
    var ntr = 400
    for i in range(ntr):  # small-loop: the late training subjects are events, so G stays positive at every test time
        if f.t[i] >= 9.0:
            f.e[i] = 1.0
    # no test time past the largest training time: scikit-survival raises there while G > 0 (lane api-gaps-tab)
    var train_hi = 0.0
    for i in range(ntr):  # small-loop: the training rows
        if f.t[i] > train_hi:
            train_hi = f.t[i]
    for i in range(ntr, f.n):  # small-loop: the test rows
        if f.t[i] > train_hi:
            f.t[i] = train_hi
    var n = 200
    var times: List[Float64] = [1.0, 2.0, 3.0, 4.0]
    var risk = List[Float64](length=n, fill=0.0)
    var multi = List[Float64](length=n * 4, fill=0.0)
    var est = List[Float64](length=n * 4, fill=0.0)
    for i in range(n):  # small-loop: the test rows' scores
        var a = f.x[(ntr + i) * 3]
        risk[i] = Float64(Int((0.8 * a - 0.3 * f.x[(ntr + i) * 3 + 1]) * 1000.0)) / 1000.0
        for k in range(4):  # small-loop: the times
            multi[i * 4 + k] = risk[i] + 0.01 * Float64(k)
            est[i * 4 + k] = exp(-exp(risk[i]) * times[k] / 10.0)
    var none = List[Float64]()
    var host_pairs = _metric(RUN_PAIRS, f, ntr, risk, 1, none, True, False, 0.0, False)
    var host_uno = _metric(RUN_PAIRS, f, ntr, risk, 1, none, False, True, 1e-8, False)
    var host_auc = _metric(RUN_AUC, f, ntr, risk, 1, times, False, False, 1e-8, False)
    var host_auc_m = _metric(RUN_AUC, f, ntr, multi, 4, times, False, False, 1e-8, False)
    var host_brier = _metric(RUN_BRIER, f, ntr, est, 4, times, False, False, 0.0, False)
    require(host_pairs[PC_DENOMINATOR] > 0.0 and host_uno[PC_DENOMINATOR] > 0.0, "comparable pairs")
    comptime if not CPU_COLUMN_BUILD:
        assert_same_words[DType.float64](_metric(RUN_PAIRS, f, ntr, risk, 1, none, True, False, 0.0, True),
                                         host_pairs, "Harrell (lifelines form), device vs host")
        assert_same_words[DType.float64](_metric(RUN_PAIRS, f, ntr, risk, 1, none, False, True, 1e-8, True),
                                         host_uno, "Uno with tau, device vs host")
        assert_same_words[DType.float64](_metric(RUN_AUC, f, ntr, risk, 1, times, False, False, 1e-8, True),
                                         host_auc, "AUC, device vs host")
        assert_same_words[DType.float64](_metric(RUN_AUC, f, ntr, multi, 4, times, False, False, 1e-8, True),
                                         host_auc_m, "AUC with a risk column per time, device vs host")
        assert_same_words[DType.float64](_metric(RUN_BRIER, f, ntr, est, 4, times, False, False, 0.0, True),
                                         host_brier, "Brier and its integral, device vs host")


def _predict(f: _Fixture, fit: _FitOut, kind: Int, device: Bool) raises -> List[Float64]:
    var m = 64
    var p = f.p
    var params = List[Float64](length=p, fill=0.0)
    for j in range(p):  # small-loop: the covariates
        params[j] = fit.beta[j] / fit.std[j]
    var u = Int(fit.scalars[COX_OUT_TIMES])
    var times: List[Float64] = [0.5, 1.0, 2.5, 5.0, 9.0]
    var width = len(times) if (kind == COX_CUMULATIVE_HAZARD or kind == COX_SURVIVAL_FUNCTION) else 1
    var out = List[Float64](length=m * width, fill=0.0)
    var q = CoxPredictRequest()
    q.m = m
    q.p = p
    q.kind = kind
    q.q = 0.6
    q.x = _a(f.x)
    q.params = _a(params)
    q.mean = _a(fit.mean)
    q.times = _a(times)
    q.nt = len(times)
    q.base_t = _a(fit.times)
    q.nb = u
    q.strata = Int(f.strata.unsafe_ptr())
    q.k = 2
    q.cumulative = _a(fit.cum)
    q.out = _a(out)
    q.width = width
    var words = q.write()
    if device:
        # A runtime `if` still instantiates run_device's kernels; the host build has no GPU target
        # ("target 'unknown' is not supported"), so the device call exists only off the host column.
        comptime if CPU_COLUMN_BUILD:
            raise Error("survival check: the device column is not built on the host column")
        else:
            run_device(words.address(), words.count())
    else:
        run_host(words.address(), words.count())
    _ = words^
    _ = len(params)
    _ = len(times)
    return out^


def test_predict_columns() raises:
    var f = _Fixture(600, 20261129)
    var fit = _fit(f, True, False, False, COX_EFRON, 0.0, False)
    var kinds: List[Int] = [COX_PARTIAL_HAZARD, COX_LOG_PARTIAL_HAZARD, COX_CUMULATIVE_HAZARD, COX_SURVIVAL_FUNCTION,
                            COX_MEDIAN, COX_PERCENTILE, COX_EXPECTATION]
    for ki in range(len(kinds)):  # small-loop: the prediction kinds
        var kind = kinds[ki]
        var host = _predict(f, fit, kind, False)
        comptime if not CPU_COLUMN_BUILD:
            assert_same_words[DType.float64](_predict(f, fit, kind, True), host,
                                             "prediction kind " + String(kind) + ", device vs host")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
