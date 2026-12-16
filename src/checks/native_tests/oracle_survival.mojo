# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The survival family against its pinned reference fixtures (lane oracle-G5, 2026-12-04; the scikit-survival
metrics: lane oracle-G5c).

`KaplanMeierFitter`, `logrank_test`, `multivariate_logrank_test`, `concordance_index` (lifelines 0.30) and
`concordance_index_censored`, `concordance_index_ipcw`, `cumulative_dynamic_auc`, `brier_score`,
`integrated_brier_score` (scikit-survival 0.28) and `CoxPHFitter` (lifelines 0.30, Efron ties) each have one file
under checks/oracle_fixtures/survival/ (written once, offline, by tools/oracle/gen_survival.py; the file names the
reference; the family's words are in its docstring). Each case writes the request the door writes
(bindings/survival_native_door.mojo `survival_km_fit`, `_logrank_run`; bindings/survival_metrics_door.mojo
`survival_concordance`, `survival_concordance_ipcw`, `survival_dynamic_auc`, `_brier`;
bindings/survival_cox_door.mojo `survival_cox_fit`) with the same output buffers and runs the host column's RUN
(survival/run.mojo `km_fit_host`, `logrank_host`, `metric_host`, `cox_fit_host`), then the door's host finish
(`logrank_finish`, the index numerator / denominator and its no-pairs refusal, the counts, the Cox PACK: params =
beta / std, se = the root of the variance's diagonal). The files are independent units across the host cores.

    pixi run mojo run -I . checks/native_tests/oracle_survival.mojo
"""
from std.math import sqrt
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, check_cases_serial, require
from checks.native_tests.oracle_fixture import (
    OracleCase, OracleFile, oracle_read, oracle_index, oracle_check_out, oracle_refused, oracle_answered,
)
from survival.run import (
    KmFitRequest, LogrankRequest, MetricRequest, RUN_PAIRS, RUN_AUC, RUN_BRIER, km_fit_host, logrank_host,
    metric_host,
    KM_OUT_ROWS, KM_OUT_POINTS, KM_OUT_MEDIAN, KM_OUT_WORDS, CoxFitRequest, cox_fit_host, COX_OUT_LOGLIK,
    COX_OUT_LL_NULL, COX_OUT_CINDEX, COX_OUT_TIMES, COX_OUT_WORDS,
)
from survival.cox import COX_EFRON
from survival.common import F64P, normal_quantile
from survival.km import KM_TABLE_COLUMNS, KM_CI_LOGLOG, KM_CI_LOG, KM_CI_PLAIN
from survival.logrank import logrank_finish
from survival.metrics import (
    PC_NUMERATOR, PC_DENOMINATOR, PC_CONCORDANT, PC_DISCORDANT, PC_TIED_RISK, PC_TIED_TIME, PC_WORDS,
)

#: One file per public name of the family.
comptime SURVIVAL_ORACLE_FILES = 10


def _slice(values: List[Float64], at: Int, count: Int) -> List[Float64]:
    var out = List[Float64](length=count, fill=0.0)
    for i in range(count):  # driver-loop: over one output block (a copy out of the door-shaped buffer)
        out[i] = values[at + i]
    return out^


def _ci(w: Int) raises -> Int:
    if w == 0:
        return KM_CI_LOGLOG
    if w == 1:
        return KM_CI_LOG
    if w == 2:
        return KM_CI_PLAIN
    raise Error("unknown CI word " + String(w))


def _km(c: OracleCase) raises -> List[List[Float64]]:
    """KaplanMeierFitter.fit: the door's request and buffers (`survival_km_fit`), the host column's `km_fit_host`."""
    var n = c.word("N", 0)
    var has_entry = c.word("HAS_ENTRY", 0) != 0
    var n_timeline = c.word("N_TIMELINE", 0)
    var dur = c.ins[0].wide.copy()
    var ev = c.ins[1].wide.copy()
    var wt = c.ins[2].wide.copy()
    var slot = 3
    var entry = List[Float64](length=1, fill=0.0)
    if has_entry:
        entry = c.ins[slot].wide.copy()
        slot += 1
    var given = List[Float64](length=1, fill=0.0)
    if n_timeline > 0:
        given = c.ins[slot].wide.copy()
    var rows_cap = n + (n if has_entry else 1)
    var pts_cap = n_timeline if n_timeline > 0 else rows_cap
    var out = List[Float64](length=rows_cap * KM_TABLE_COLUMNS + 8 * pts_cap + KM_OUT_WORDS, fill=0.0)
    var base = Int(out.unsafe_ptr())
    var req = KmFitRequest()
    req.n = n
    req.has_entry = has_entry
    req.n_timeline = n_timeline
    req.ci = _ci(c.word("CI", 0))
    req.z = normal_quantile(1.0 - 0.5 * c.real("ALPHA", 0.05))
    req.dur = Int(dur.unsafe_ptr())
    req.ev = Int(ev.unsafe_ptr())
    req.wt = Int(wt.unsafe_ptr())
    req.entry = Int(entry.unsafe_ptr()) if has_entry else 0
    req.timeline = Int(given.unsafe_ptr())
    req.out_table = base
    req.out_t = base + 8 * rows_cap * KM_TABLE_COLUMNS
    req.out_s = req.out_t + 8 * pts_cap
    req.out_v = req.out_s + 8 * pts_cap
    req.out_band = req.out_v + 8 * pts_cap
    req.out_cdf = req.out_band + 16 * pts_cap
    req.out_cdf_band = req.out_cdf + 8 * pts_cap
    req.out_scalars = req.out_cdf_band + 16 * pts_cap
    km_fit_host(req)
    _ = len(dur)  # the inputs stay alive through the run above (their addresses are in the request)
    _ = len(ev)
    _ = len(wt)
    _ = len(entry)
    _ = len(given)
    var t0 = rows_cap * KM_TABLE_COLUMNS
    var sb = t0 + 8 * pts_cap  # the scalars (req.out_scalars)
    var rows = Int(out[sb + KM_OUT_ROWS])
    var m = Int(out[sb + KM_OUT_POINTS])
    var res = List[List[Float64]]()
    var counts: List[Float64] = [Float64(rows), Float64(m)]
    res.append(counts^)
    res.append(_slice(out, t0, m))
    res.append(_slice(out, t0 + pts_cap, m))
    var outs = c.word("OUTS", 1)
    if outs >= 2:
        res.append(_slice(out, t0 + 3 * pts_cap, 2 * m))
        var median: List[Float64] = [out[sb + KM_OUT_MEDIAN]]
        res.append(median^)
    if outs >= 3:
        res.append(_slice(out, t0 + 2 * pts_cap, m))
    if outs >= 4:
        res.append(_slice(out, 0, rows * KM_TABLE_COLUMNS))
    return res^


def _logrank(c: OracleCase) raises -> List[List[Float64]]:
    """logrank_test / multivariate_logrank_test: the door's `_logrank_run` (request, host RUN, finish)."""
    var n = c.word("N", 0)
    var k = c.word("K", 2)
    if n < 1 or k < 2:
        raise Error("ValueError: the log-rank test needs at least two groups and one subject")
    var dur = c.ins[0].wide.copy()
    var ev = c.ins[1].wide.copy()
    var wt = c.ins[2].wide.copy()
    var given = c.ins[3].wide.copy()
    var codes = List[Int32](length=n, fill=Int32(0))
    for i in range(n):  # driver-loop: over the subjects (the fixture's group codes as the door's int32 words)
        codes[i] = Int32(Int(given[i]))
    var z = List[Float64](length=k, fill=0.0)
    var v = List[Float64](length=(k - 1) * (k - 1), fill=0.0)
    var req = LogrankRequest()
    req.n = n
    req.k = k
    req.dur = Int(dur.unsafe_ptr())
    req.ev = Int(ev.unsafe_ptr())
    req.wt = Int(wt.unsafe_ptr())
    req.codes = Int(codes.unsafe_ptr())
    req.t0 = c.real("T0", -1.0)
    req.weighting = c.word("WEIGHTING", 0)
    req.p = c.real("P", 0.0)
    req.q = c.real("Q", 0.0)
    req.out_z = Int(z.unsafe_ptr())
    req.out_v = Int(v.unsafe_ptr())
    logrank_host(req)
    _ = len(dur)
    _ = len(ev)
    _ = len(wt)
    _ = len(codes)
    var test = logrank_finish(z, v, k)
    var res = List[List[Float64]]()
    var stat: List[Float64] = [test.statistic]
    var pv: List[Float64] = [test.p_value]
    res.append(stat^)
    res.append(pv^)
    return res^


def _pairs(c: OracleCase) raises -> List[List[Float64]]:
    """concordance_index: the door's `survival_concordance` request (lifelines' scores negated into risks), the
    host RUN, the door's no-pairs refusal and index."""
    var n = c.word("N", 0)
    var t = c.ins[0].wide.copy()
    var s = c.ins[1].wide.copy()
    var e = c.ins[2].wide.copy()
    var counts = List[Float64](length=PC_WORDS, fill=0.0)
    var req = MetricRequest(RUN_PAIRS)
    req.n = n
    req.t = Int(t.unsafe_ptr())
    req.e = Int(e.unsafe_ptr())
    req.risk = Int(s.unsafe_ptr())
    req.negate = c.word("FORM", 0) == 0
    req.tol = c.real("TOL", 0.0)
    req.out = Int(counts.unsafe_ptr())
    metric_host(req)
    _ = len(t)
    _ = len(s)
    _ = len(e)
    if not (counts[PC_DENOMINATOR] > 0.0):
        raise Error("ValueError: concordance_index: no comparable pairs (every subject censored, or no event before "
                    + "another subject's time)")
    return _cindex_slots(counts)


def _cindex_slots(counts: List[Float64]) -> List[List[Float64]]:
    """The index, then the counts (concordant, discordant, tied_risk, tied_time) as the door packs them."""
    var res = List[List[Float64]]()
    var cidx: List[Float64] = [counts[PC_NUMERATOR] / counts[PC_DENOMINATOR]]
    res.append(cidx^)
    var tail: List[Float64] = [counts[PC_CONCORDANT], counts[PC_DISCORDANT], counts[PC_TIED_RISK],
                               counts[PC_TIED_TIME]]
    res.append(tail^)
    return res^


def _ipcw(c: OracleCase) raises -> List[List[Float64]]:
    """concordance_index_ipcw: the door's `survival_concordance_ipcw` request (Uno's weights from the training data's
    censoring curve, tau), the host RUN, the no-pairs refusal."""
    var t = c.ins[0].wide.copy()
    var e = c.ins[1].wide.copy()
    var s = c.ins[2].wide.copy()
    var tt = c.ins[3].wide.copy()
    var te = c.ins[4].wide.copy()
    var counts = List[Float64](length=PC_WORDS, fill=0.0)
    var req = MetricRequest(RUN_PAIRS)
    req.n = c.word("N", 0)
    req.t = Int(t.unsafe_ptr())
    req.e = Int(e.unsafe_ptr())
    req.risk = Int(s.unsafe_ptr())
    req.tol = c.real("TOL", 1e-8)
    req.weighted = True
    req.ntr = c.word("NTR", 0)
    req.train_t = Int(tt.unsafe_ptr())
    req.train_e = Int(te.unsafe_ptr())
    req.has_tau = c.word("HAS_TAU", 0) != 0
    req.tau = c.real("TAU", 0.0)
    req.out = Int(counts.unsafe_ptr())
    metric_host(req)
    _ = len(t)
    _ = len(e)
    _ = len(s)
    _ = len(tt)
    _ = len(te)
    if not (counts[PC_DENOMINATOR] > 0.0):
        raise Error("ValueError: concordance_index_ipcw: no comparable pairs")
    return _cindex_slots(counts)


def _auc(c: OracleCase) raises -> List[List[Float64]]:
    """cumulative_dynamic_auc: the door's `survival_dynamic_auc` request, the host RUN; the AUC per time and the
    mean."""
    var nt = c.word("NT", 1)
    var t = c.ins[0].wide.copy()
    var e = c.ins[1].wide.copy()
    var s = c.ins[2].wide.copy()
    var tt = c.ins[3].wide.copy()
    var te = c.ins[4].wide.copy()
    var times = c.ins[5].wide.copy()
    var auc = List[Float64](length=nt, fill=0.0)
    var mean: List[Float64] = [0.0]
    var req = MetricRequest(RUN_AUC)
    req.n = c.word("N", 0)
    req.t = Int(t.unsafe_ptr())
    req.e = Int(e.unsafe_ptr())
    req.risk = Int(s.unsafe_ptr())
    req.cols = c.word("COLS", 1)
    req.tol = c.real("TOL", 1e-8)
    req.ntr = c.word("NTR", 0)
    req.train_t = Int(tt.unsafe_ptr())
    req.train_e = Int(te.unsafe_ptr())
    req.nt = nt
    req.times = Int(times.unsafe_ptr())
    req.out = Int(auc.unsafe_ptr())
    req.out_scalar = Int(mean.unsafe_ptr())
    metric_host(req)
    _ = len(t)
    _ = len(e)
    _ = len(s)
    _ = len(tt)
    _ = len(te)
    _ = len(times)
    var res = List[List[Float64]]()
    res.append(auc^)
    res.append(mean^)
    return res^


def _brier(c: OracleCase) raises -> List[List[Float64]]:
    """brier_score (the times as given, the scores) or integrated_brier_score (INTEGRATED 1: the trapezoid integral
    over the time range): the door's `_brier` request and the host RUN."""
    var nt = c.word("NT", 1)
    var t = c.ins[0].wide.copy()
    var e = c.ins[1].wide.copy()
    var s = c.ins[2].wide.copy()
    var tt = c.ins[3].wide.copy()
    var te = c.ins[4].wide.copy()
    var times = c.ins[5].wide.copy()
    var scores = List[Float64](length=nt, fill=0.0)
    var area: List[Float64] = [0.0]
    var req = MetricRequest(RUN_BRIER)
    req.n = c.word("N", 0)
    req.t = Int(t.unsafe_ptr())
    req.e = Int(e.unsafe_ptr())
    req.risk = Int(s.unsafe_ptr())
    req.cols = nt
    req.ntr = c.word("NTR", 0)
    req.train_t = Int(tt.unsafe_ptr())
    req.train_e = Int(te.unsafe_ptr())
    req.nt = nt
    req.times = Int(times.unsafe_ptr())
    req.out = Int(scores.unsafe_ptr())
    req.out_scalar = Int(area.unsafe_ptr())
    metric_host(req)
    _ = len(t)
    _ = len(e)
    _ = len(s)
    _ = len(tt)
    _ = len(te)
    # the times the run read and the scores it wrote stay alive past it on the integrated branch too, where neither
    # is named again (nfix 2026-12-06, AGENTS.md part 6 lifetimes)
    _ = len(times)
    _ = len(scores)
    var res = List[List[Float64]]()
    if c.word("INTEGRATED", 0) != 0:
        res.append(area^)
        return res^
    res.append(times^)
    res.append(scores^)
    return res^


def _cox(c: OracleCase) raises -> List[List[Float64]]:
    """CoxPHFitter.fit: the door's `survival_cox_fit` request and buffers (Efron ties, lifelines' fit options),
    `cox_fit_host`, then the door's PACK of params_, standard_errors_, log_likelihood_, log_likelihood_null_,
    concordance_index_ and (BASELINE) baseline_timeline_ and baseline_cumulative_hazard_."""
    var n = c.word("N", 0)
    var p = c.word("P", 1)
    var k = c.word("K", 1)
    var x = c.ins[0].wide.copy()
    var dur = c.ins[1].wide.copy()
    var ev = c.ins[2].wide.copy()
    var wt = c.ins[3].wide.copy()
    var given_strata = c.ins[4].wide.copy()
    var given_cluster = c.ins[5].wide.copy()
    var ent = c.ins[6].wide.copy()
    var codes = List[Int32](length=n, fill=Int32(0))
    var cluster = List[Int32](length=n, fill=Int32(0))
    for i in range(n):  # driver-loop: over the subjects (the fixture's label codes as the door's int32 words)
        codes[i] = Int32(Int(given_strata[i]))
        cluster[i] = Int32(Int(given_cluster[i]))
    var beta0 = List[Float64](length=p, fill=0.0)
    var pen = List[Float64](length=p, fill=c.real("PENALIZER", 0.0))
    var out_mean = List[Float64](length=p, fill=0.0)
    var out_std = List[Float64](length=p, fill=0.0)
    var out_beta = List[Float64](length=p, fill=0.0)
    var out_grad = List[Float64](length=p, fill=0.0)
    var out_hess = List[Float64](length=p * p, fill=0.0)
    var out_variance = List[Float64](length=p * p, fill=0.0)
    var out_times = List[Float64](length=n, fill=0.0)
    var out_hazard = List[Float64](length=n * k, fill=0.0)
    var out_cumulative = List[Float64](length=n * k, fill=0.0)
    var out_survival = List[Float64](length=n * k, fill=0.0)
    var out_scalars = List[Float64](length=COX_OUT_WORDS, fill=0.0)
    var req = CoxFitRequest()
    req.n = n
    req.p = p
    req.k = k
    req.has_strata = c.word("HAS_STRATA", 0) != 0
    req.ties = COX_EFRON
    req.x = Int(x.unsafe_ptr())
    req.t = Int(dur.unsafe_ptr())
    req.e = Int(ev.unsafe_ptr())
    req.w = Int(wt.unsafe_ptr())
    req.codes = Int(codes.unsafe_ptr())
    req.has_cluster = c.word("HAS_CLUSTER", 0) != 0
    req.cluster = Int(cluster.unsafe_ptr())
    req.n_clusters = c.word("N_CLUSTERS", 0)
    req.robust = c.word("ROBUST", 0) != 0
    req.has_entry = c.word("HAS_ENTRY", 0) != 0
    req.entry = Int(ent.unsafe_ptr())
    req.beta0 = Int(beta0.unsafe_ptr())
    req.pen = Int(pen.unsafe_ptr())
    req.l1_ratio = c.real("L1_RATIO", 0.0)
    req.out_mean = Int(out_mean.unsafe_ptr())
    req.out_std = Int(out_std.unsafe_ptr())
    req.out_beta = Int(out_beta.unsafe_ptr())
    req.out_grad = Int(out_grad.unsafe_ptr())
    req.out_hess = Int(out_hess.unsafe_ptr())
    req.out_variance = Int(out_variance.unsafe_ptr())
    req.out_times = Int(out_times.unsafe_ptr())
    req.out_hazard = Int(out_hazard.unsafe_ptr())
    req.out_cumulative = Int(out_cumulative.unsafe_ptr())
    req.out_survival = Int(out_survival.unsafe_ptr())
    req.out_scalars = Int(out_scalars.unsafe_ptr())
    cox_fit_host(req)
    _ = len(x)
    _ = len(dur)
    _ = len(ev)
    _ = len(wt)
    _ = len(codes)
    _ = len(cluster)
    _ = len(ent)
    _ = len(beta0)
    _ = len(pen)
    # every output the fit writes through the request stays alive past it (nfix 2026-12-06, AGENTS.md part 6: Mojo
    # frees a local at its last named use). out_mean, out_grad, out_hess, out_hazard and out_survival were never
    # named again, so they were freed before cox_fit_host ran; the fit's own buffers (steps.d, the work rows) took
    # their blocks and publish_fit / the baseline then wrote into them: log_likelihood_null_ (evaluated last) read a
    # mixed state (-722.58 for lifelines' -733.82, above the maximum) while log_likelihood_ (before the writes) was
    # right, and the heap broke (test_cox_ll_null_probe rc 139 in List._realloc, the Linux run of 77389f4a07).
    _ = len(out_mean)
    _ = len(out_grad)
    _ = len(out_hess)
    _ = len(out_hazard)
    _ = len(out_survival)
    var params = List[Float64](length=p, fill=0.0)
    var se = List[Float64](length=p, fill=0.0)
    for j in range(p):  # small-loop(p: coefficients, the door's PACK)
        params[j] = out_beta[j] / out_std[j]
        se[j] = sqrt(out_variance[j * p + j])
    var res = List[List[Float64]]()
    res.append(params^)
    res.append(se^)
    var ll: List[Float64] = [out_scalars[COX_OUT_LOGLIK]]
    var ll0: List[Float64] = [out_scalars[COX_OUT_LL_NULL]]
    var cidx: List[Float64] = [out_scalars[COX_OUT_CINDEX]]
    res.append(ll^)
    res.append(ll0^)
    res.append(cidx^)
    var u = Int(out_scalars[COX_OUT_TIMES])
    res.append(_slice(out_times, 0, u))
    res.append(_slice(out_cumulative, 0, u * k))
    return res^


def _run(c: OracleCase) raises -> List[List[Float64]]:
    if c.op == "SURV_OP_KM":
        return _km(c)
    if c.op == "SURV_OP_LOGRANK":
        return _logrank(c)
    if c.op == "SURV_OP_PAIRS":
        return _pairs(c)
    if c.op == "SURV_OP_IPCW":
        return _ipcw(c)
    if c.op == "SURV_OP_AUC":
        return _auc(c)
    if c.op == "SURV_OP_BRIER":
        return _brier(c)
    if c.op == "SURV_OP_COX":
        return _cox(c)
    raise Error("unknown survival operation " + c.op)


def _run_case(c: OracleCase) raises:
    var results = List[List[Float64]]()
    try:
        results = _run(c)
    except e:
        oracle_refused(c, String(e))
        return
    oracle_answered(c)
    if len(c.outs) > len(results):
        raise Error(c.label() + ": " + String(len(c.outs)) + " output slots, the call gives " + String(len(results)))
    for o in range(len(c.outs)):  # small-loop(the case's output slots)
        oracle_check_out(c, o, results[o])


def _survival_file(unit: Int) raises:
    """Every case of the unit-th fixture; one error naming each failing case."""
    var paths = oracle_index("survival")
    var fx = oracle_read(paths[unit], "survival")
    var failures = String("")
    for k in range(len(fx.cases)):  # driver-loop: over one endpoint's cases (each one native request)
        try:
            _run_case(fx.cases[k])
        except e:
            failures += "\n      " + String(e)
    if failures.byte_length() > 0:
        raise Error(fx.endpoint + " (" + fx.reference + "):" + failures)


def test_cox_ll_null_probe() raises:
    """PROBE (lane oracle-2, 2026-12-05; delete once decided): the CoxPHFitter cases efron_ties, ridge and
    elastic_net gave log_likelihood_null_ -722.58 / -722.59 / -722.60 for lifelines' -733.8220041506622 inside
    test_survival_oracle, while robust and cluster (the same data, the same null value) passed and the fitted
    log_likelihood_ passed in all: an impossible value (above the maximum -726.89) that changes with the case. This
    runs every Cox case on the calling thread with no region open, forward then backward, and prints each case's
    log_likelihood_null_ (slot 3): equal to the fixture in both orders means the failure needs the concurrent files of
    check_cases (shared state in the product); a wrong value here is a deterministic defect of the non-robust path."""
    var paths = oracle_index("survival")
    for f in range(len(paths)):  # driver-loop: over the fixture files (probe)
        var fx = oracle_read(paths[f], "survival")
        if fx.endpoint != "mojolearn.CoxPHFitter":
            continue
        for sweep in range(2):  # driver-loop: forward, then backward (probe)
            for i in range(len(fx.cases)):  # driver-loop: over the Cox cases (probe)
                var k = i if sweep == 0 else len(fx.cases) - 1 - i
                if fx.cases[k].op != "SURV_OP_COX":
                    continue
                var res = _cox(fx.cases[k])
                print("PROBE cox_ll_null sweep", sweep, fx.cases[k].label(), "ll", res[2][0], "ll_null", res[3][0])


def test_survival_oracle_serial_probe() raises:
    """PROBE (lane audit-o2, 2026-12-05; delete with test_cox_ll_null_probe once decided): the same ten files one
    after another on the calling thread (`check_cases_serial`: no pool region open, no other file running beside the
    Cox fits). The failing values reproduce to the last digit on two runs (17abe8ac9f, 66c0e260e1), so no timing race;
    yet the robust and cluster cases, whose extra steps only READ the fit's state (survival/run.mojo cox_fit_host:
    cox_score_residuals, _host_sandwich), pass on the same data. Read with the probe above: this passing while
    test_survival_oracle fails names the concurrent files / the nested region (check_cases runs the Cox file on the
    calling thread with every split inline while the other nine run on the pool); this failing too names the Cox
    fit itself in the files' order."""
    check_cases_serial("survival oracle (serial probe)", len(oracle_index("survival")), _survival_file)


def test_survival_oracle() raises:
    var n = len(oracle_index("survival"))
    require(n == SURVIVAL_ORACLE_FILES, "src/checks/oracle_fixtures/survival/INDEX lists " + String(n)
            + " files, expected " + String(SURVIVAL_ORACLE_FILES) + " (one per public name)")
    check_cases("survival oracle", n, _survival_file)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
