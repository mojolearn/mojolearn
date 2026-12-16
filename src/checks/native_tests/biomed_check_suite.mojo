# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The biomedical additions' host column against values that follow from the mathematics (lane NEW-BIOMED,
2026-12-06; suite module, no `main`: checks/native_tests/biomed_check.mojo runs `run_checks`). The reference-library
comparisons are checks/native_tests/oracle_biomed_suite.mojo's.

TIME-VARYING COX, the counting-process risk set (survival/cox_tv.mojo module note). Rows (start, stop, event):
A (0, 4] event, B (4, 9] event, C (0, 9] censored. At beta = 0 a Breslow tie-free log partial likelihood is
-sum over events of log |risk set|. At t = 4: A and C are at risk, B is NOT (start 4 is not < 4) -> log 2; at t = 9:
B (4 < 9 <= 9) and C -> log 2: loglik = -2 log 2. With B's start moved to 3.999, B is at risk at t = 4 too:
-log 3 - log 2. SPLITTING: a subject's (0, 10] cut into (0, 5] (no event) and (5, 10] (the event) with the same
covariate leaves every risk set unchanged, so at any beta the loglik and gradient are the uncut table's. ONE
INTERVAL PER SUBJECT starting at 0 is the plain fit (no entry is >= any event time > 0): the same words.
CONCORDANCE: rows (start, stop, event, eta): A (0,5] 1 2, B (0,8] 0 1, C (0,3] 1 0, D (4,8] 1 3. t = 3 (C, eta 0):
A, B at risk, both larger: 2 pairs, 0 concordant; t = 5 (A, eta 2): B (1 < 2, concordant), D (3 > 2): 2 pairs, 1;
t = 8 (D, eta 3): B (stop 8, censored, at risk; 1 < 3): 1 pair, 1. C = 2 / 5.
THE LONG TABLE: base (id 7, start 0, stop 10, event 1, age 50); changes x = 1 at 3, x = 1 at 6 (redundant), x = 2 at
8, x = 5 at 10 (at the stop: dropped) -> (0, 3] x NaN, (3, 8] x 1, (8, 10] x 2 with the event on the last row only.
With cumulative_sum the redundant change counts: (0, 3] 0, (3, 6] 1, (6, 8] 2, (8, 10] 4. to_long_format of durations
(5, 2.5, 9, 0.5): the rows (0, 5], (0, 2.5], (0, 9], (0, 0.5] (lifelines: start 0, stop the duration).
SURVIVAL ALONG A PATH: params 0.5, mean 0, baseline cumulative hazard 0.1 at t = 2 and 0.3 at t = 5. A constant
path x = 1 on (0, 10]: H(5) = 0.3 e^0.5. A path x = 0 on (0, 3], x = 1 on (3, 10]: H(5) = 0.1 + 0.2 e^0.5.
COMBAT with eb=False and no covariates: the design is the batch indicators, so gamma_hat_j is batch j's mean of the
standardized data and delta_hat_j its variance; the adjusted batch j is ((s - gamma_hat_j) / sqrt(delta_hat_j))
sqrt(var_pooled) + grand: its mean is the grand mean and its variance (ddof 1) var_pooled, for every batch.
ECG: compare_annotations of ref [100, 200, 300] and test [102, 205, 400] with window 10 (wfdb's walk traced in the
test): two matches, one false detection, one missed beat; mean |error| 3.5, mean error -3.5. HRV of beats
[0, 100, 200, 310, 400] at fs = 100: RR 1000, 1000, 1100, 900 ms: mean 1000; SDNN sqrt(20000 / 3); differences 0,
100, -200: RMSSD sqrt(50000 / 3), pNN50 200 / 3 percent, SDSD sqrt(70000 / 3 / 2) (deviations 100/3, 400/3,
-500/3: squares sum 420000 / 9 = 46666.67, over 2); mean HR 60.
"""
from std.math import exp, log, sqrt, nan
from checks.native_tests.testsuite_cases import require
from survival.common import F64P, I32P
from checks.libm_ref import exp as libm_exp
from survival.cox import HostCoxSteps, cox_prepare, column_moments, COX_BRESLOW, COX_EFRON
from survival.cox_tv import (
    CoxTvTable, CoxTvFit, CoxTvRoles, CoxTvOptions, CoxTvPlan, COX_TV_NO_COLUMN, cox_tv_table, cox_tv_finish,
    cox_tv_concordance_host,
)
from survival.run import run_host
from survival.cox_tv_long import covariate_timeline, to_long_format_columns
from survival.cox_tv_diag import tv_path_bounds, tv_path_host, _km_transform
from survival.cox_path import CoxPathSpec, cox_path_host, cox_path_factor
from combat.combat_work import CombatSpec, COMBAT_CONFOUNDED_TEXT
from combat.combat import combat_fit, combat_transform
from ecg.qrs import (
    pt_design, pt_detect_host, correct_peaks_host, compare_host, rr_host, mean_hr_host, hrv_host, ecg_rows_check,
    ECG_MONOTONE_TEXT, ECG_PEAK_RANGE_TEXT,
)
from ecg.qrs_body import CMP_WORDS, HRV_WORDS, CP_UP, IP32, pt_line_body
from signal.sig_body import SigPtr


def _near(a: Float64, b: Float64, tol: Float64) -> Bool:
    return abs(a - b) <= tol * max(1.0, abs(b))


def _p(values: List[Float64]) -> F64P:
    return F64P(unsafe_from_address=Int(values.unsafe_ptr()))


def check_km_transform_order() raises:
    """proportional_hazard_test's 'km' time transform (survival/cox_tv_diag.mojo `_km_transform`): 1 - S(t) of ONE
    Kaplan-Meier fit over every row, read at each event time, whatever order the event times come in (lifelines fits
    KaplanMeierFitter on all durations; a stratified model hands the times strata first). Rows (stop, event), no
    entry times, unit weights: (1,1) (2,1) (3,1) (5,1) (4,0): the factors 1 - d/Y at 1, 2, 3, 5 are 4/5, 3/4, 2/3, 0,
    so 1 - S = 0.2, 0.4, 0.6, 1.0. Rows (1,1) (2,1) (2,1) (3,1) (4,0): at 1, 2, 3: 4/5, 2/4, 1/2, so 1 - S = 0.2,
    0.6, 0.8, and a time present twice (two strata) takes its value once."""
    var stop: List[Float64] = [1.0, 2.0, 3.0, 5.0, 4.0]
    var event: List[Float64] = [1.0, 1.0, 1.0, 1.0, 0.0]
    var weight: List[Float64] = [1.0, 1.0, 1.0, 1.0, 1.0]
    var none: List[Float64] = [0.0]
    var times: List[Float64] = [3.0, 5.0, 1.0, 2.0]  # strata first: (3, 5) then (1, 2)
    var want: List[Float64] = [0.6, 1.0, 0.2, 0.4]
    var got = _km_transform(_p(none), False, _p(stop), _p(event), _p(weight), 5, times)
    for q in range(4):
        require(_near(got[q], want[q], 1e-12), "km transform, unsorted times: event " + String(q) + " got "
                + String(got[q]) + ", want " + String(want[q]))
    var stop2: List[Float64] = [1.0, 2.0, 2.0, 3.0, 4.0]
    var times2: List[Float64] = [2.0, 3.0, 1.0, 2.0]  # strata first: (2, 3) then (1, 2)
    var want2: List[Float64] = [0.6, 0.8, 0.2, 0.6]
    var got2 = _km_transform(_p(none), False, _p(stop2), _p(event), _p(weight), 5, times2)
    # native-fix3: read through their addresses; named after the last call so none is freed before it reads them
    _ = len(none)
    _ = len(stop)
    _ = len(stop2)
    _ = len(event)
    _ = len(weight)
    for q in range(4):
        require(_near(got2[q], want2[q], 1e-12), "km transform, a time in two strata: event " + String(q) + " got "
                + String(got2[q]) + ", want " + String(want2[q]))


def _loglik(x: List[Float64], start: List[Float64], stop: List[Float64], e: List[Float64], mean: List[Float64],
            std: List[Float64], beta: Float64, ties: Int) raises -> Tuple[Float64, Float64]:
    """The step of a one-covariate (start, stop] table at standardized beta, with the given moments."""
    var n = len(stop)
    var w = List[Float64](length=n, fill=1.0)
    var codes = List[Int32](length=n, fill=Int32(0))
    var d = cox_prepare(_p(x), _p(stop), _p(e), _p(w), I32P(unsafe_from_address=Int(codes.unsafe_ptr())), False,
                        _p(start), True, n, 1, 1, mean.copy(), std.copy())
    var steps = HostCoxSteps(d^)
    var b = List[Float64](length=1, fill=beta)
    var step = steps.evaluate(b, ties)
    _ = len(w)
    _ = len(codes)
    return (step.loglik, step.grad[0])


def check_tv_boundaries() raises:
    var x: List[Float64] = [0.0, 1.0, 2.0]
    var start: List[Float64] = [0.0, 4.0, 0.0]
    var stop: List[Float64] = [4.0, 9.0, 9.0]
    var e: List[Float64] = [1.0, 1.0, 0.0]
    var mean: List[Float64] = [1.0]
    var std: List[Float64] = [1.0]
    var got = _loglik(x, start, stop, e, mean, std, 0.0, COX_BRESLOW)[0]
    require(_near(got, -2.0 * log(2.0), 1e-14), "an event at another interval's start: -2 log 2, got " + String(got))
    var start2: List[Float64] = [0.0, 3.999, 0.0]
    var got2 = _loglik(x, start2, stop, e, mean, std, 0.0, COX_BRESLOW)[0]
    require(_near(got2, -log(3.0) - log(2.0), 1e-14), "B at risk at t = 4: -log 3 - log 2, got " + String(got2))


def check_tv_split_invariance() raises:
    var mean: List[Float64] = [1.0]
    var std: List[Float64] = [1.0]
    var x1: List[Float64] = [1.0, 0.0, 2.0]
    var s1: List[Float64] = [0.0, 0.0, 0.0]
    var t1: List[Float64] = [10.0, 6.0, 8.0]
    var e1: List[Float64] = [1.0, 1.0, 0.0]
    var x2: List[Float64] = [1.0, 1.0, 0.0, 2.0]
    var s2: List[Float64] = [0.0, 5.0, 0.0, 0.0]
    var t2: List[Float64] = [5.0, 10.0, 6.0, 8.0]
    var e2: List[Float64] = [0.0, 1.0, 1.0, 0.0]
    var forms: List[Int] = [COX_EFRON, COX_BRESLOW]
    for f in range(len(forms)):  # small-loop(both tie forms)
        var ties = forms[f]
        var a = _loglik(x1, s1, t1, e1, mean, std, 0.4, ties)
        var b = _loglik(x2, s2, t2, e2, mean, std, 0.4, ties)
        require(_near(a[0], b[0], 1e-13) and _near(a[1], b[1], 1e-13),
                "splitting an interval moved the partial likelihood: " + String(a[0]) + " vs " + String(b[0]))


def check_tv_equals_plain() raises:
    var x: List[Float64] = [0.5, -1.0, 2.0, 0.0, 1.5]
    var stop: List[Float64] = [3.0, 5.0, 5.0, 7.0, 9.0]
    var e: List[Float64] = [1.0, 1.0, 0.0, 1.0, 1.0]
    var zeros: List[Float64] = [0.0, 0.0, 0.0, 0.0, 0.0]
    var m = column_moments(_p(x), 5, 1)
    var n = 5
    var w = List[Float64](length=n, fill=1.0)
    var codes = List[Int32](length=n, fill=Int32(0))
    var plain = HostCoxSteps(cox_prepare(_p(x), _p(stop), _p(e), _p(w), I32P(unsafe_from_address=Int(codes.unsafe_ptr())),
                                         False, _p(zeros), False, n, 1, 1, m[0].copy(), m[1].copy()))
    var tv = HostCoxSteps(cox_prepare(_p(x), _p(stop), _p(e), _p(w), I32P(unsafe_from_address=Int(codes.unsafe_ptr())),
                                      False, _p(zeros), True, n, 1, 1, m[0].copy(), m[1].copy()))
    # native-fix2 (2026-12-08): x, stop, e and zeros named after the second prepare reads them by address (their last
    # named use was `_p(...)` in its argument list, so Mojo could free them before cox_prepare read them: AGENTS.md
    # part 6; only w and codes were kept, and the time-varying prepare gathered freed words)
    _ = len(x)
    _ = len(stop)
    _ = len(e)
    _ = len(zeros)
    var beta: List[Float64] = [0.7]
    var a = plain.evaluate(beta, COX_EFRON)
    var b = tv.evaluate(beta, COX_EFRON)
    require(a.loglik == b.loglik and a.grad[0] == b.grad[0] and a.hess[0] == b.hess[0],
            "one interval per subject from 0: the time-varying step differs from the plain step")
    _ = len(w)
    _ = len(codes)


def _tv_fit_table(table: List[Float32], n: Int, robust: Bool, with_id: Bool) raises -> CoxTvFit:
    """A time-varying fit on the host column of the float32 table [start, stop, event, id, x] (with_id) or
    [start, stop, event, x]."""
    var roles = CoxTvRoles(0, 1, 2, 3 if with_id else COX_TV_NO_COLUMN, COX_TV_NO_COLUMN, COX_TV_NO_COLUMN)
    var options = CoxTvOptions()
    options.robust = robust
    var t = cox_tv_table(Int(table.unsafe_ptr()), n, 5 if with_id else 4, roles)
    var plan = CoxTvPlan(t^, options, List[Float64]())
    run_host(plan.address(), plan.count())
    var fit = cox_tv_finish(plan, nan[DType.float64]())
    _ = len(table)
    return fit^


def check_tv_robust_cluster_split() raises:
    """THE CLUSTERED SANDWICH (R's coxph(..., cluster = id)): a subject's score residual over its intervals is the sum
    of its pieces' (the counting-process martingale is additive over (start, stop] pieces with the same covariate),
    so cutting every subject's (0, T] at T / 2 with id_col given leaves params_ and the robust standard_errors_
    unchanged (to the Newton tolerance: the standardization's moments differ between the two tables, the published
    units do not). Without id_col the cut table's pieces are separate clusters and the robust errors move."""
    var subjects = 12
    var whole = List[Float32](length=subjects * 5, fill=Float32(0.0))
    var cut = List[Float32](length=2 * subjects * 5, fill=Float32(0.0))
    for i in range(subjects):  # small-loop(the fixture's subjects)
        var x = Float32(Float64(i % 4) - 1.5 + 0.13 * Float64(i))
        var stop = Float32(2.0 + Float64((i * 7) % 11))
        var ev = Float32(1.0) if i % 3 != 0 else Float32(0.0)
        var half = stop / Float32(2.0)
        var row: List[Float32] = [Float32(0.0), stop, ev, Float32(i), x]
        var first: List[Float32] = [Float32(0.0), half, Float32(0.0), Float32(i), x]
        var second: List[Float32] = [half, stop, ev, Float32(i), x]
        for c in range(5):  # small-loop(the five columns)
            whole[i * 5 + c] = row[c]
            cut[(2 * i) * 5 + c] = first[c]
            cut[(2 * i + 1) * 5 + c] = second[c]
    var a = _tv_fit_table(whole, subjects, True, True)
    var b = _tv_fit_table(cut, 2 * subjects, True, True)
    require(_near(a.summary.params[0], b.summary.params[0], 1e-6),
            "cutting the intervals moved params_: " + String(a.summary.params[0]) + " vs " + String(b.summary.params[0]))
    require(_near(a.summary.se[0], b.summary.se[0], 1e-6),
            "cutting the intervals moved the clustered robust error: " + String(a.summary.se[0]) + " vs "
            + String(b.summary.se[0]))
    var cut4 = List[Float32](length=2 * subjects * 4, fill=Float32(0.0))
    for r in range(2 * subjects):  # small-loop(the cut table's rows without the id column)
        cut4[r * 4 + 0] = cut[r * 5 + 0]
        cut4[r * 4 + 1] = cut[r * 5 + 1]
        cut4[r * 4 + 2] = cut[r * 5 + 2]
        cut4[r * 4 + 3] = cut[r * 5 + 4]
    var unclustered = _tv_fit_table(cut4, 2 * subjects, True, False)
    require(not _near(unclustered.summary.se[0], b.summary.se[0], 1e-6),
            "without id_col the pieces are separate clusters: the robust error should differ from the clustered one")


def check_tv_concordance() raises:
    var t = CoxTvTable()
    t.n = 4
    t.p = 1
    t.start = [0.0, 0.0, 0.0, 4.0]
    t.stop = [5.0, 8.0, 3.0, 8.0]
    t.event = [1.0, 0.0, 1.0, 1.0]
    var eta: List[Float64] = [2.0, 1.0, 0.0, 3.0]
    var c = cox_tv_concordance_host(t, eta)
    require(_near(c, 0.4, 1e-15), "start-stop concordance 2 / 5, got " + String(c))


def check_timeline() raises:
    # columns: id, start, stop, event, age
    var base: List[Float64] = [7.0, 0.0, 10.0, 1.0, 50.0]
    var cid: List[Float64] = [7.0, 7.0, 7.0, 7.0]
    var ct: List[Float64] = [3.0, 6.0, 8.0, 10.0]
    var cv: List[Float64] = [1.0, 1.0, 2.0, 5.0]
    var tl = covariate_timeline(_p(base), 1, 5, 0, 1, 2, 3, _p(cid), _p(ct), _p(cv), 4, 1, False, 0.0)
    require(tl.rows == 3, "three intervals (a redundant change and one at the stop dropped), got " + String(tl.rows))
    var want_start: List[Float64] = [0.0, 3.0, 8.0]
    var want_stop: List[Float64] = [3.0, 8.0, 10.0]
    var want_event: List[Float64] = [0.0, 0.0, 1.0]
    for r in range(3):  # small-loop(the three intervals)
        require(tl.base[r * 5 + 1] == want_start[r] and tl.base[r * 5 + 2] == want_stop[r]
                and tl.base[r * 5 + 3] == want_event[r] and tl.base[r * 5 + 4] == 50.0 and tl.base[r * 5] == 7.0,
                "interval " + String(r) + " of the split table")
    require(tl.covariates[0] != tl.covariates[0], "before the first change the covariate is NaN")
    require(tl.covariates[1] == 1.0 and tl.covariates[2] == 2.0, "the covariates in force")
    var cs = covariate_timeline(_p(base), 1, 5, 0, 1, 2, 3, _p(cid), _p(ct), _p(cv), 4, 1, True, 0.0)
    # lane fix-trees-meta (native checks 193a89cbe1: "four intervals, got 2"): the four lists are read through their
    # addresses, and this call was their last named use, so Mojo could free them before the call read them
    # (AGENTS.md part 6): named again here
    _ = len(base)
    _ = len(cid)
    _ = len(ct)
    _ = len(cv)
    require(cs.rows == 4, "cumulative_sum keeps the repeated change: four intervals, got " + String(cs.rows))
    var want_sum: List[Float64] = [0.0, 1.0, 2.0, 4.0]
    for r in range(4):  # small-loop(the four intervals)
        require(cs.covariates[r] == want_sum[r], "the running sum on interval " + String(r))


def check_long_format() raises:
    """lifelines `to_long_format`: every row's one interval (0, duration]: start 0, stop the duration (lane faults r2:
    survival/sabotage/tv_long_stop.patch writes stop = 2 x duration)."""
    var duration: List[Float64] = [5.0, 2.5, 9.0, 0.5]
    var start = List[Float64](length=4, fill=-1.0)
    var stop = List[Float64](length=4, fill=-1.0)
    to_long_format_columns(_p(duration), 4, _p(start), _p(stop))
    for i in range(4):  # small-loop(the four rows)
        require(start[i] == 0.0 and stop[i] == duration[i],
                "long format row " + String(i) + ": (" + String(start[i]) + ", " + String(stop[i]) + "]")


def check_path_survival() raises:
    var ids: List[Float64] = [1.0, 2.0, 2.0]
    var start: List[Float64] = [0.0, 0.0, 3.0]
    var stop: List[Float64] = [10.0, 3.0, 10.0]
    var x: List[Float64] = [1.0, 0.0, 1.0]
    var codes = List[Int32](length=3, fill=Int32(0))
    var mean: List[Float64] = [0.0]
    var params: List[Float64] = [0.5]
    var bt: List[Float64] = [2.0, 5.0]
    var bh: List[Float64] = [0.1, 0.3]
    var times: List[Float64] = [5.0]
    var cum = List[Float64](length=2, fill=0.0)
    var surv = List[Float64](length=2, fill=0.0)
    var bounds = tv_path_bounds(_p(ids), _p(start), 3)
    tv_path_host(bounds, _p(start), _p(stop), _p(x), I32P(unsafe_from_address=Int(codes.unsafe_ptr())), False,
                 _p(mean), _p(params), 1, _p(bt), _p(bh), 2, 1, _p(times), 1, _p(cum), _p(surv))
    # native-fix3 (native checks 5767d8c673: "H(5) = 0.3 e^0.5, got 0.0"): every input list is read through its
    # address and its last named use was the _p(...) in the arguments, so Mojo could free it before the call read it
    # (AGENTS.md part 6; the same defect c62f95377f fixed in check_covariate_timeline): named again here
    _ = len(ids)
    _ = len(start)
    _ = len(stop)
    _ = len(x)
    _ = len(mean)
    _ = len(params)
    _ = len(bt)
    _ = len(bh)
    _ = len(times)
    # cpc1-0083 ("H(5) = 0.3 e^0.5, got 0.4946163812100385", which IS 0.3 e^0.5 to 1 ulp): std.math's float64 exp is
    # not accurate to 1e-14, so the reference is the C library's exp (checks/libm_ref.mojo). Never the product's own
    # exp (survival.common `expd`, which tv_path_host's survival uses): that would compare the product with itself
    var e_half = libm_exp(0.5)
    require(_near(cum[0], 0.3 * e_half, 1e-14), "a constant path: H(5) = 0.3 e^0.5, got " + String(cum[0]))
    require(_near(cum[1], 0.1 + 0.2 * e_half, 1e-14), "a switching path: H(5) = 0.1 + 0.2 e^0.5, got "
            + String(cum[1]))
    require(_near(surv[1], libm_exp(-cum[1]), 1e-15), "survival is exp(-H)")
    _ = len(codes)


def _combat_table() -> List[Float32]:
    """Two sites (1, 2) of five subjects, two features; site 2 shifted and scaled."""
    var t: List[Float32] = [
        1, 1.0, 10.0, 1, 1.4, 10.6, 1, 0.8, 9.7, 1, 1.2, 10.1, 1, 0.9, 10.4,
        2, 3.0, 14.0, 2, 3.9, 15.1, 2, 2.4, 13.2, 2, 3.3, 14.8, 2, 2.7, 13.9,
    ]
    return t^


def check_combat_least_squares() raises:
    var table = _combat_table()
    var spec = CombatSpec()
    spec.batch_col = 0
    spec.eb = False
    var model = combat_fit(Int(table.unsafe_ptr()), 10, 3, spec, True)
    var out = List[Float32](length=20, fill=Float32(0))
    combat_transform(model, spec, Int(table.unsafe_ptr()), 10, 3, Int(out.unsafe_ptr()), True)
    _ = len(table)  # audit native-fix3 D: read through its address by the calls above (AGENTS.md part 6)
    for f in range(2):  # small-loop(the two features)
        for j in range(2):  # small-loop(the two sites)
            var s = 0.0
            for i in range(5):
                s += Float64(out[(5 * j + i) * 2 + f])
            var m = s / 5.0
            var ss = 0.0
            for i in range(5):
                var v = Float64(out[(5 * j + i) * 2 + f]) - m
                ss += v * v
            require(_near(m, model.grand_mean[f], 1e-5), "site " + String(j) + " mean after harmonization equals"
                    + " the grand mean (feature " + String(f) + ")")
            require(_near(ss / 4.0, model.var_pooled[f], 1e-4), "site " + String(j) + " variance after"
                    + " harmonization equals the pooled variance (feature " + String(f) + ")")


def check_combat_refusals() raises:
    var table = _combat_table()
    var spec = CombatSpec()
    spec.batch_col = 0
    var model = combat_fit(Int(table.unsafe_ptr()), 10, 3, spec, True)
    var held: List[Float32] = [3, 1.0, 10.0]
    var out = List[Float32](length=2, fill=Float32(0))
    var refused = False
    try:
        combat_transform(model, spec, Int(held.unsafe_ptr()), 1, 3, Int(out.unsafe_ptr()), True)
    except e:
        refused = String(e).find("are not part of the training dataset") >= 0
    _ = out^
    _ = len(table)  # audit native-fix3 D: read through their addresses by the calls above (AGENTS.md part 6)
    _ = len(held)
    require(refused, "a site never seen at fit is refused in neuroCombatFromTraining's words")
    # a categorical covariate equal to the site: confounded. Two feature columns, so the default empirical Bayes fit
    # reaches the design (one feature is refused first, in its own words: check_combat_zero_variance_and_labels)
    var conf: List[Float32] = [
        1, 0, 1.0, 0.2, 1, 0, 1.4, 0.5, 1, 0, 0.8, 0.1, 2, 1, 3.0, 1.2, 2, 1, 3.9, 1.6, 2, 1, 2.4, 0.9,
    ]
    var cspec = CombatSpec()
    cspec.batch_col = 0
    cspec.categorical.append(1)
    var text = String("")
    try:
        _ = combat_fit(Int(conf.unsafe_ptr()), 6, 4, cspec, True)
    except e:
        text = String(e)
    _ = len(conf)  # audit native-fix3 D: read through its address by the fit above
    require(text == COMBAT_CONFOUNDED_TEXT, "a covariate confounded with the sites is refused in words, got: " + text)


def check_combat_reference() raises:
    var table = _combat_table()
    var spec = CombatSpec()
    spec.batch_col = 0
    spec.has_ref = True
    spec.ref_label = 1.0
    var model = combat_fit(Int(table.unsafe_ptr()), 10, 3, spec, True)
    var out = List[Float32](length=20, fill=Float32(0))
    combat_transform(model, spec, Int(table.unsafe_ptr()), 10, 3, Int(out.unsafe_ptr()), True)
    for i in range(5):  # small-loop(the reference site's rows)
        for f in range(2):
            require(out[i * 2 + f] == table[i * 3 + 1 + f], "the reference site's rows are unchanged")


def _combat_refusal(table: List[Float32], n: Int, c: Int, spec: CombatSpec) -> String:
    try:
        _ = combat_fit(Int(table.unsafe_ptr()), n, c, spec, True)
    except e:
        return String(e)
    return String("")


def check_combat_reference_every_form() raises:
    """With ref_batch the reference column of the design is all ones, so every non-reference row's adjustment adds
    gamma*_ref: neuroCombat sets gamma*_ref = 0 and delta*_ref = 1 in all three forms (find_parametric_adjustments,
    find_non_parametric_adjustments, find_non_eb_adjustments). Exact words, every form."""
    var table = _combat_table()
    for form in range(3):  # small-loop(parametric, non-parametric, least squares)
        var spec = CombatSpec()
        spec.batch_col = 0
        spec.has_ref = True
        spec.ref_label = 2.0
        spec.parametric = form != 1
        spec.eb = form != 2
        var model = combat_fit(Int(table.unsafe_ptr()), 10, 3, spec, True)
        for f in range(2):  # small-loop(features; the reference is batch index 1)
            require(model.gamma_star[2 + f] == 0.0 and model.delta_star[2 + f] == 1.0,
                    "form " + String(form) + ": the reference batch's gamma* is 0 and delta* is 1")
        var out = List[Float32](length=20, fill=Float32(0))
        combat_transform(model, spec, Int(table.unsafe_ptr()), 10, 3, Int(out.unsafe_ptr()), True)
        for i in range(5, 10):  # small-loop(the reference site's rows)
            for f in range(2):
                require(out[i * 2 + f] == table[i * 3 + 1 + f], "form " + String(form)
                        + ": the reference site's rows are unchanged")


def check_combat_mean_only_and_fixed_point() raises:
    """mean_only: delta* = 1 exactly and gamma* = (t2 gamma_hat + gamma_bar) / (t2 + 1) (neuroCombat's postmean with
    n = 1, d = 1). Parametric: at convergence (relative change <= 1e-4) gamma* and delta* satisfy it_sol's equations
    g = (t2 n gamma_hat + d gamma_bar) / (t2 n + d) and d = (sum (S - g)^2 / 2 + b) / (n / 2 + a - 1) to about the
    tolerance, with S = (Y - grand - mod) / sqrt(var_pooled) rebuilt here from the table and the fitted words."""
    var table = _combat_table()
    var spec = CombatSpec()
    spec.batch_col = 0
    spec.mean_only = True
    var mo = combat_fit(Int(table.unsafe_ptr()), 10, 3, spec, True)
    for j in range(2):  # small-loop(sites)
        for f in range(2):
            var cell = j * 2 + f
            require(mo.delta_star[cell] == 1.0, "mean_only: delta* is 1")
            var want = (mo.t2[j] * mo.gamma_hat[cell] + mo.gamma_bar[j]) / (mo.t2[j] + 1.0)
            require(_near(mo.gamma_star[cell], want, 1e-12), "mean_only: gamma* is the postmean with n = d = 1")
    var pspec = CombatSpec()
    pspec.batch_col = 0
    var m = combat_fit(Int(table.unsafe_ptr()), 10, 3, pspec, True)
    for j in range(2):  # small-loop(sites; five rows each, rows 5 j .. 5 j + 4)
        for f in range(2):
            var cell = j * 2 + f
            var g = m.gamma_star[cell]
            var dd = m.delta_star[cell]
            var nj = 5.0
            var wg = (m.t2[j] * nj * m.gamma_hat[cell] + dd * m.gamma_bar[j]) / (m.t2[j] * nj + dd)
            require(abs(g - wg) <= 1e-3 * max(abs(g), 1e-3), "it_sol fixed point for gamma* (site " + String(j)
                    + ", feature " + String(f) + ")")
            var sum2 = 0.0
            for i in range(5 * j, 5 * j + 5):  # small-loop(the site's rows)
                var s = (Float64(table[i * 3 + 1 + f]) - m.grand_mean[f] - m.mod_mean[i * 2 + f]) / sqrt(m.var_pooled[f])
                sum2 += (s - g) * (s - g)
            var wd = (0.5 * sum2 + m.b_prior[j]) / (nj / 2.0 + m.a_prior[j] - 1.0)
            require(abs(dd - wd) <= 1e-3 * dd, "it_sol fixed point for delta* (site " + String(j) + ", feature "
                    + String(f) + ")")
    require(m.scalars[10] >= 1.0, "the parametric solve ran at least one step")


def check_combat_held_out_row() raises:
    """TRANSFORM uses the fitted words only: a training subject transformed alone gets its fit_transform row exactly,
    and a held-out subject's row does not depend on the other rows given with it."""
    var table = _combat_table()
    var spec = CombatSpec()
    spec.batch_col = 0
    var model = combat_fit(Int(table.unsafe_ptr()), 10, 3, spec, True)
    var full = List[Float32](length=20, fill=Float32(0))
    combat_transform(model, spec, Int(table.unsafe_ptr()), 10, 3, Int(full.unsafe_ptr()), True)
    for i in range(10):  # small-loop(each training subject alone)
        var row: List[Float32] = [table[i * 3], table[i * 3 + 1], table[i * 3 + 2]]
        var one = List[Float32](length=2, fill=Float32(0))
        combat_transform(model, spec, Int(row.unsafe_ptr()), 1, 3, Int(one.unsafe_ptr()), True)
        _ = len(row)  # audit native-fix3 D: read through its address by the transform above
        require(one[0] == full[i * 2] and one[1] == full[i * 2 + 1], "subject " + String(i)
                + " transformed alone equals its row of the whole table")


def check_combat_zero_variance_and_labels() raises:
    """convert_zeroes: feature 2 constant within site 0.1 (two rows: their mean is exactly the value, so the
    variance is exactly 0) gives delta_hat 0 there, which becomes 1 (finite output). A ref_batch of 0.2 (a float64
    that is not a float32) names the site column's float32(0.2). eb with one feature is refused (no prior over
    features)."""
    var t: List[Float32] = [
        0.1, 1.0, 5.0, 0.1, 1.4, 5.0,
        0.2, 3.0, 7.0, 0.2, 3.9, 8.1, 0.2, 2.4, 6.2, 0.2, 3.3, 7.8,
    ]
    var spec = CombatSpec()
    spec.batch_col = 0
    spec.has_ref = True
    spec.ref_label = 0.2
    var model = combat_fit(Int(t.unsafe_ptr()), 6, 3, spec, True)
    require(model.delta_hat[1] == 1.0, "a feature constant within a site has delta_hat 1 there (convert_zeroes)")
    var out = List[Float32](length=12, fill=Float32(0))
    combat_transform(model, spec, Int(t.unsafe_ptr()), 6, 3, Int(out.unsafe_ptr()), True)
    _ = len(t)  # audit native-fix3 D: read through its address by the calls above
    for i in range(12):  # small-loop(the harmonized words)
        require(out[i] == out[i] and abs(Float64(out[i])) < 1.0e30, "harmonized word " + String(i) + " is finite")
    var one: List[Float32] = [1, 1.0, 2, 1.5, 1, 0.7, 2, 2.5, 1, 1.1, 2, 2.0]
    var ospec = CombatSpec()
    ospec.batch_col = 0
    var text = _combat_refusal(one, 6, 2, ospec)
    require(text.find("needs at least two feature columns") >= 0, "eb with one feature is refused, got: " + text)
    ospec.eb = False
    require(_combat_refusal(one, 6, 2, ospec) == "", "eb=False with one feature is fitted")


def check_combat_partial_confounding() raises:
    """A continuous covariate whose mean differs by site but overlaps: not refused; site_covariate_r2_ is
    1 - (within-site sum of squares) / (total sum of squares about the mean), here derived by hand: age 20, 30, 40,
    50 at site 1 (mean 35, within SS 500) and 40, 50, 60, 70 at site 2 (mean 55, within SS 500); grand mean 45,
    total SS 1800 (deviations -25 -15 -5 5 -5 5 15 25): r2 = 1 - 1000 / 1800 = 4 / 9, design column 2 (after the two
    site indicators). The
    same covariate equal to 10 x the site is fully confounded and refused."""
    var t: List[Float32] = [
        1, 20, 1.0, 9.0, 1, 30, 1.4, 9.6, 1, 40, 0.8, 9.1, 1, 50, 1.3, 9.9,
        2, 40, 3.0, 14.0, 2, 50, 3.9, 15.1, 2, 60, 2.4, 13.2, 2, 70, 3.3, 14.8,
    ]
    var spec = CombatSpec()
    spec.batch_col = 0
    spec.continuous.append(1)
    var model = combat_fit(Int(t.unsafe_ptr()), 8, 4, spec, True)
    require(_near(model.scalars[11], 4.0 / 9.0, 1e-9), "site_covariate_r2_ is 1 - 1000 / 1800, got "
            + String(model.scalars[11]))
    require(model.scalars[12] == 2.0, "site_covariate_column_ is design column 2")
    for i in range(8):  # small-loop(rows: age = 10 x site + 0 -> a combination of the site indicators)
        t[i * 4 + 1] = Float32(10.0 * Float64(t[i * 4]))
    require(_combat_refusal(t, 8, 4, spec) == COMBAT_CONFOUNDED_TEXT, "a covariate equal to a combination of the"
            + " site indicators is refused")
    var plain = _combat_table()
    var m2 = combat_fit(Int(plain.unsafe_ptr()), 10, 3, CombatSpec(), True)
    require(m2.scalars[11] == 0.0 and m2.scalars[12] == -1.0, "without covariates the diagnostic is 0 at column -1")
    _ = len(plain)


def check_ecg_compare_and_hrv() raises:
    var annot: List[Int32] = [100, 200, 300]  # the reference annotation (`ref` is a reserved word in Mojo)
    var test: List[Int32] = [102, 205, 400]
    var matching = List[Int32](length=3, fill=Int32(-1))
    var stats = List[List[Float64]]()
    var addresses = List[Int]()
    for j in range(CMP_WORDS):  # small-loop(the statistics' buffers)
        stats.append(List[Float64](length=1, fill=0.0))
    for j in range(CMP_WORDS):  # small-loop(their addresses)
        addresses.append(Int(stats[j].unsafe_ptr()))
    compare_host(1, Int(annot.unsafe_ptr()), 3, Int(test.unsafe_ptr()), 3, 10, Int(matching.unsafe_ptr()), addresses)
    _ = len(annot)  # audit native-fix3 D: read through their addresses by the call above (AGENTS.md part 6)
    _ = len(test)
    require(stats[0][0] == 2.0 and stats[1][0] == 1.0 and stats[2][0] == 1.0, "tp 2, fp 1, fn 1")
    require(_near(stats[3][0], 2.0 / 3.0, 1e-15) and _near(stats[4][0], 2.0 / 3.0, 1e-15), "sensitivity and +P 2/3")
    require(stats[6][0] == 3.5 and stats[7][0] == -3.5, "timing error: mean |e| 3.5, mean e -3.5")
    require(matching[0] == 0 and matching[1] == 1 and matching[2] == -1, "the matching")
    var beats: List[Int32] = [0, 100, 200, 310, 400]
    var hrv = List[List[Float64]]()
    var hrv_at = List[Int]()
    for j in range(HRV_WORDS):  # small-loop(the measures' buffers)
        hrv.append(List[Float64](length=1, fill=0.0))
    for j in range(HRV_WORDS):  # small-loop(their addresses)
        hrv_at.append(Int(hrv[j].unsafe_ptr()))
    hrv_host(1, Int(beats.unsafe_ptr()), 5, 100.0, hrv_at)
    require(_near(hrv[0][0], 1000.0, 1e-15), "mean NN 1000 ms")
    require(_near(hrv[1][0], sqrt(20000.0 / 3.0), 1e-14), "SDNN sqrt(20000 / 3)")
    require(_near(hrv[2][0], sqrt(50000.0 / 3.0), 1e-14), "RMSSD sqrt(50000 / 3)")
    require(_near(hrv[3][0], sqrt(420000.0 / 9.0 / 2.0), 1e-14), "SDSD sqrt(46666.67 / 2)")
    require(_near(hrv[4][0], 200.0 / 3.0, 1e-14), "pNN50 200 / 3 percent")
    require(_near(hrv[5][0], 60.0, 1e-15), "mean heart rate 60")
    var rr = List[Float64](length=5, fill=0.0)
    var counts = List[Int32](length=1, fill=Int32(0))
    rr_host(1, Int(beats.unsafe_ptr()), 5, 100.0, True, 0.95, True, 1.05, True, Int(rr.unsafe_ptr()),
            Int(counts.unsafe_ptr()))
    _ = len(beats)  # audit native-fix3 D: read through its address by the calls above
    require(counts[0] == 2 and rr[0] == 1.0 and rr[1] == 1.0 and rr[2] != rr[2],
            "calc_rr in seconds with [0.95, 1.05]: the two 1 s intervals kept, NaN after")


def check_ecg_detect_and_correct() raises:
    """A pulse train (narrow Gaussian beats of width 4 samples every 288 samples at fs = 360, 75 beats per minute,
    a slow baseline wave): every beat found within 8 samples, none extra; a second identical line gives the same
    beats (lines are independent units); correct_peaks moves a guess 5 samples off back onto the peak."""
    var fs = 360.0
    var n = 360 * 12
    var sig = List[Float32](length=2 * n, fill=Float32(0))
    var truth = List[Int]()
    var p0 = 300
    while p0 < n - 100:  # small-loop(the beats of the fixture)
        truth.append(p0)
        p0 += 288
    for t in range(n):  # small-loop(the samples of the fixture)
        var v = 0.1 * Float64(sin_approx(Float64(t) / 720.0))
        for k in range(len(truth)):
            var d = Float64(t - truth[k]) / 4.0
            if abs(d) < 10.0:
                v += exp(-0.5 * d * d)
        sig[t] = Float32(v)
        sig[n + t] = Float32(v)
    var design = pt_design(fs, 5.0, 15.0, 3, n)
    var beats = List[Int32](length=2 * n, fill=Int32(-1))
    var counts = List[Int32](length=2, fill=Int32(0))
    pt_detect_host(Int(sig.unsafe_ptr()), 2, n, fs, design, Int(beats.unsafe_ptr()), Int(counts.unsafe_ptr()))
    require(Int(counts[0]) == len(truth), "every beat found once: " + String(counts[0]) + " of " + String(len(truth)))
    for k in range(len(truth)):  # small-loop(the beats)
        require(abs(Int(beats[k]) - truth[k]) <= 8, "beat " + String(k) + " within 8 samples")
        require(beats[k] == beats[n + k], "the second line's beats are the first line's")
    var guess: List[Int32] = [Int32(truth[3] - 5), -1]
    var fixed = List[Int32](length=2, fill=Int32(-1))
    correct_peaks_host(Int(sig.unsafe_ptr()), 1, n, Int(guess.unsafe_ptr()), 2, 20, 50, CP_UP, Int(fixed.unsafe_ptr()))
    _ = len(sig)  # audit native-fix3 D: read through their addresses by the calls above
    _ = len(guess)
    require(Int(fixed[0]) == truth[3] and fixed[1] == -1, "correct_peaks moved the guess onto the peak")


def _cmp_one(annot: List[Int32], test: List[Int32], window: Int) -> Tuple[List[Int32], List[Float64]]:
    """compare_host on one line (`annot` the reference annotation): the matching row and the CMP_WORDS statistics."""
    var matching = List[Int32](length=max(len(annot), 1), fill=Int32(-1))
    var stats = List[List[Float64]]()
    var addresses = List[Int]()
    for j in range(CMP_WORDS):  # small-loop(the statistics' buffers)
        stats.append(List[Float64](length=1, fill=0.0))
    for j in range(CMP_WORDS):  # small-loop(their addresses)
        addresses.append(Int(stats[j].unsafe_ptr()))
    compare_host(1, Int(annot.unsafe_ptr()), len(annot), Int(test.unsafe_ptr()), len(test), window,
                 Int(matching.unsafe_ptr()), addresses)
    var flat = List[Float64]()
    for j in range(CMP_WORDS):  # small-loop(the statistics)
        flat.append(stats[j][0])
    return (matching^, flat^)


def check_ecg_compare_rules() raises:
    """wfdb 6.x Comparator (wfdb/processing/evaluate.py):
    (1) STRICT WINDOW: ref [100], test [110], window 10: |diff| = 10 is not < 10: no match; tp 0, fp 1, fn 1.
    (2) A TEST BEAT IS NEVER MATCHED TWICE: ref [100, 108, 116, 124], test [100, 125], window 30. r0: closest t0
    (diff 0); r1's closest is t0 at 8, not contested (8 >= 0): r0 -> t0, last matched 0, cursor 1. r1: closest t1
    (17); r2's closest t1 at 9 < 17: contested; the beat before t1 is t0 = last matched: no match, cursor stays. r2:
    closest t1 (9); r3's t1 at 1 < 9: contested; t0 again is not after the last matched (wfdb 4.x compared it with
    r1's match, -1, and matched r2 to t0 a second time: tp 3, fp -1). r3 -> t1. So [0, -1, -1, 1], tp 2, fp 0, fn 2.
    (3) A decreasing location is refused in wfdb's words."""
    var r1: List[Int32] = [100]
    var t1: List[Int32] = [110]
    var one = _cmp_one(r1, t1, 10)
    require(one[0][0] == -1 and one[1][0] == 0.0 and one[1][1] == 1.0 and one[1][2] == 1.0,
            "a distance equal to window_width is not a match")
    var r2: List[Int32] = [100, 108, 116, 124]
    var t2: List[Int32] = [100, 125]
    var two = _cmp_one(r2, t2, 30)
    require(two[0][0] == 0 and two[0][1] == -1 and two[0][2] == -1 and two[0][3] == 1,
            "no test beat is matched twice (wfdb 6.x last_matched_test_num)")
    require(two[1][0] == 2.0 and two[1][1] == 0.0 and two[1][2] == 2.0, "tp 2, fp 0, fn 2")
    require(_near(two[1][3], 0.5, 1e-15) and two[1][4] == 1.0, "sensitivity 2 / 4, positive predictivity 2 / 2")
    var bad: List[Int32] = [200, 100]
    var text = String("")
    try:
        ecg_rows_check(Int(bad.unsafe_ptr()), 1, 2, -1, True, ECG_MONOTONE_TEXT)
    except e:
        text = String(e)
    _ = len(bad)  # audit native-fix3 D: read through its address by the check above
    require(text == ECG_MONOTONE_TEXT, "a decreasing reference location is refused, got: " + text)
    var equal: List[Int32] = [100, 100, -1]
    ecg_rows_check(Int(equal.unsafe_ptr()), 1, 3, -1, True, ECG_MONOTONE_TEXT)  # equal locations are allowed
    _ = len(equal)


def check_ecg_rr_bounds() raises:
    """wfdb hr.py: calc_rr keeps rr > min_rr and rr < max_rr (both exclusive); calc_mean_hr returns 0 when none is
    left and computes 60 / mean(rr) * fs in samples. Beats [0, 100, 200, 310, 400] at fs 100: RR 1.0, 1.0, 1.1, 0.9 s.
    min_rr 1.0: only 1.1 (the two equal to the bound dropped). max_rr 1.0: only 0.9. In samples, mean of 100, 100, 110,
    90 = 100, HR 60 / 100 * 100 = 60."""
    var beats: List[Int32] = [0, 100, 200, 310, 400]
    var rr = List[Float64](length=5, fill=0.0)
    var counts = List[Int32](length=1, fill=Int32(0))
    rr_host(1, Int(beats.unsafe_ptr()), 5, 100.0, True, 1.0, True, 0.0, False, Int(rr.unsafe_ptr()),
            Int(counts.unsafe_ptr()))
    require(counts[0] == 1 and _near(rr[0], 1.1, 1e-15), "min_rr 1.0 keeps only rr > 1.0")
    rr_host(1, Int(beats.unsafe_ptr()), 5, 100.0, True, 0.0, False, 1.0, True, Int(rr.unsafe_ptr()),
            Int(counts.unsafe_ptr()))
    require(counts[0] == 1 and _near(rr[0], 0.9, 1e-15), "max_rr 1.0 keeps only rr < 1.0")
    _ = len(beats)  # audit native-fix3 D: read through their addresses by the calls above (AGENTS.md part 6)
    var hr = List[Float64](length=1, fill=-1.0)
    var r1: List[Float64] = [1.0, nan[DType.float64]()]
    mean_hr_host(1, Int(r1.unsafe_ptr()), 2, 0.0, True, 0.0, False, 0.5, True, Int(hr.unsafe_ptr()))
    _ = len(r1)
    require(hr[0] == 0.0, "calc_mean_hr with no interval left is 0 (wfdb), got " + String(hr[0]))
    var rs: List[Float64] = [100.0, 100.0, 110.0, 90.0]
    mean_hr_host(1, Int(rs.unsafe_ptr()), 4, 100.0, False, 0.0, False, 0.0, False, Int(hr.unsafe_ptr()))
    _ = len(rs)
    require(_near(hr[0], 60.0, 1e-15), "calc_mean_hr in samples: 60 / 100 * 100")


def check_ecg_correct_window() raises:
    """wfdb 6.x shift_peaks: the window sig[max(0, i - r) : min(i + r + 1, n)] includes i + r, and an early peak's
    result is window start + offset. Spikes of 1 at 8 and 30 on a line of 200 zeros, smooth_window_size 101 (y = x
    less a moving average of at most 1/101), guesses [3, 20], radius 10, 'up': the guess 20 reaches 30 (= 20 + r, the
    window's last sample; wfdb 4.x stopped one short), the guess 3 reaches 8 (window [0, 14); wfdb 4.x returned -6).
    A guess r or more samples past the end is refused (numpy's empty argmax)."""
    var n = 200
    var sig = List[Float32](length=n, fill=Float32(0))
    sig[8] = Float32(1)
    sig[30] = Float32(1)
    var guess: List[Int32] = [3, 20]
    var fixed = List[Int32](length=2, fill=Int32(-1))
    correct_peaks_host(Int(sig.unsafe_ptr()), 1, n, Int(guess.unsafe_ptr()), 2, 10, 101, CP_UP, Int(fixed.unsafe_ptr()))
    _ = len(sig)  # audit native-fix3 D: read through their addresses by the calls in this check (AGENTS.md part 6)
    _ = len(guess)
    require(fixed[0] == 8 and fixed[1] == 30, "early peak to 8, window end included: got " + String(fixed[0]) + ", "
            + String(fixed[1]))
    var far: List[Int32] = [210, -1]
    var text = String("")
    try:
        ecg_rows_check(Int(far.unsafe_ptr()), 1, 2, n + 10, False, ECG_PEAK_RANGE_TEXT)
    except e:
        text = String(e)
    _ = len(far)
    require(text == ECG_PEAK_RANGE_TEXT, "a peak whose window starts past the signal is refused")
    var near: List[Int32] = [209, -1]
    ecg_rows_check(Int(near.unsafe_ptr()), 1, 2, n + 10, False, ECG_PEAK_RANGE_TEXT)  # its window [199, 200) is kept
    _ = len(near)


def _pt_place(mut w: List[Float32], mut f: List[Float32], mut d: List[Float32], loc: Int, h: Float32, hf: Float32,
              s: Float32):
    """One candidate: an integrator triangle (h / 2, h, h / 2) peaking at loc, a band-passed peak |f| = hf at loc and
    a derivative magnitude s two samples before it (inside the 150 ms window)."""
    w[loc - 1] = h * Float32(0.5)
    w[loc] = h
    w[loc + 1] = h * Float32(0.5)
    f[loc] = hf
    d[loc - 2] = s


def _pt_run(w: List[Float32], f: List[Float32], d: List[Float32], n: Int, fs: Float32) -> List[Int]:
    var beats = List[Int32](length=n, fill=Int32(-1))
    var reg = List[Int32](length=n, fill=Int32(0))
    var counts = List[Int32](length=1, fill=Int32(0))
    pt_line_body(0, n, fs, SigPtr(unsafe_from_address=Int(f.unsafe_ptr())), SigPtr(unsafe_from_address=Int(d.unsafe_ptr())),
                 SigPtr(unsafe_from_address=Int(w.unsafe_ptr())), IP32(unsafe_from_address=Int(beats.unsafe_ptr())),
                 IP32(unsafe_from_address=Int(reg.unsafe_ptr())), IP32(unsafe_from_address=Int(counts.unsafe_ptr())),
                 n)
    _ = len(reg)  # audit native-fix3 D: written through its address by the body above (AGENTS.md part 6)
    var got = List[Int]()
    for k in range(Int(counts[0])):  # small-loop(the line's beats)
        got.append(Int(beats[k]))
    return got^


def check_ecg_pt_decisions() raises:
    """Pan-Tompkins' decision rules on crafted integrator / band-passed / derivative lines (pt_line_body directly), fs
    100: refractory 20 samples, QRS window +-7, T-wave window 36, learning 200. Beats of height 1 (w, |f|, slope)
    every 80 samples from 40 (RR 0.8 s, regular). Learning gives NPKI = NPKF = mean / 2 ~ 0.015, SPK = 1/3, rising.
      REFRACTORY: a 0.5 candidate 10 samples after the beat at 1240 is merged into it (the larger kept): 1250 absent.
      T WAVE: a 0.9 candidate 30 samples after the beat at 440 with maximal slope 0.3 < 0.5 x 1 is a T wave (absent;
      it raises NPKI and NPKF to ~0.126); the same 30 samples after 840 with slope 0.6 >= 0.5 is a QRS (870 present).
      SEARCH-BACK: the beat at 1640 has height 0.25: under THRESHOLD I1 (~0.35 with the rhythm regular: no halving)
      so a noise peak; at 1720 the gap from 1560 is 160 >= 1.66 x RR AVERAGE2 (80) = 132.8, and the gap's largest
      integrator sample (1640, 0.25) passes I2 (~0.18) with |f| 0.25 above F2: 1640 is a beat.
    So the beats are every schedule position and 870, nothing else."""
    var n = 2000
    var w = List[Float32](length=n, fill=Float32(0))
    var f = List[Float32](length=n, fill=Float32(0))
    var d = List[Float32](length=n, fill=Float32(0))
    var want = List[Int]()
    for k in range(25):  # small-loop(the schedule)
        var loc = 40 + 80 * k
        var h = Float32(0.25) if loc == 1640 else Float32(1)
        _pt_place(w, f, d, loc, h, h, Float32(1))
        want.append(loc)
        if loc == 840:
            want.append(870)
    _pt_place(w, f, d, 470, Float32(0.9), Float32(0.9), Float32(0.3))   # a T wave: rejected by slope
    _pt_place(w, f, d, 870, Float32(0.9), Float32(0.9), Float32(0.6))   # steep enough: a QRS
    _pt_place(w, f, d, 1250, Float32(0.5), Float32(0.5), Float32(1))    # inside the refractory period of 1240
    var got = _pt_run(w, f, d, n, Float32(100))
    var same = len(got) == len(want)
    if same:
        for k in range(len(want)):  # small-loop(the beats)
            if got[k] != want[k]:
                same = False
    var shown = String("")
    for k in range(len(got)):  # small-loop(the beats, for the message)
        shown += String(got[k]) + " "
    require(same, "the decisions: want every schedule beat and 870 (no 470, no 1250; 1640 by search-back), got " + shown)


def _pulse_train(fs: Float64, n: Int, start: Float64, period: Float64, width: Float64) -> Tuple[List[Float32], List[Int]]:
    """Gaussian beats (sd `width` seconds) every `period` seconds from `start`, on a slow wave; positions in samples."""
    var sig = List[Float32](length=n, fill=Float32(0))
    var truth = List[Int]()
    var at = start
    while Int(at * fs + 0.5) < n - Int(0.3 * fs):  # small-loop(the beats of the fixture)
        truth.append(Int(at * fs + 0.5))
        at += period
    var sd = width * fs
    for t in range(n):  # small-loop(the samples of the fixture)
        var v = 0.1 * sin_approx(Float64(t) / (2.0 * fs))
        for k in range(len(truth)):  # small-loop(the beats near t)
            var z = Float64(t - truth[k]) / sd
            if abs(z) < 10.0:
                v += exp(-0.5 * z * z)
        sig[t] = Float32(v)
    return (sig^, truth^)


def check_ecg_detect_fs_scaling() raises:
    """Every window is a time scaled by fs: the same pulse train (beats of sd 11 ms every 0.8 s) sampled at 128, 250
    and 500 Hz gives every beat once, within 25 ms, at each rate (a window fixed in samples, e.g. 200 Hz's 40-sample
    refractory, would merge or split beats at another rate)."""
    var rates: List[Float64] = [128.0, 250.0, 500.0]
    for r in range(len(rates)):  # small-loop(the sampling rates)
        var fs = rates[r]
        var n = Int(12.0 * fs)
        var made = _pulse_train(fs, n, 0.83, 0.8, 4.0 / 360.0)
        var design = pt_design(fs, 5.0, 15.0, 3, n)
        var beats = List[Int32](length=n, fill=Int32(-1))
        var counts = List[Int32](length=1, fill=Int32(0))
        pt_detect_host(Int(made[0].unsafe_ptr()), 1, n, fs, design, Int(beats.unsafe_ptr()), Int(counts.unsafe_ptr()))
        require(Int(counts[0]) == len(made[1]), "fs " + String(fs) + ": every beat found once: " + String(counts[0])
                + " of " + String(len(made[1])))
        for k in range(len(made[1])):  # small-loop(the beats)
            require(abs(Int(beats[k]) - made[1][k]) <= Int(0.025 * fs), "fs " + String(fs) + ": beat " + String(k)
                    + " within 25 ms")


def sin_approx(x: Float64) -> Float64:
    """sin(x) by its Taylor series around the nearest multiple of 2 pi (a fixture's slow wave only)."""
    var two_pi = 6.283185307179586
    var y = x - two_pi * Float64(Int(x / two_pi))
    var term = y
    var s = y
    for k in range(1, 12):  # small-loop(twelve series terms)
        term = -term * y * y / Float64((2 * k) * (2 * k + 1))
        s += term
    return s


def check_cox_path() raises:
    """THE EXACT-L1 PATH (survival/cox_path.mojo). With normalize=False the scale is 1, so the shared step at the
    published coefficients gives g = grad loglik in the covariates' units, and the optimality (KKT) conditions of
    -loglik / n + alpha sum f_k (l1 |b_k| + (1 - l1) b_k^2 / 2) hold at every alpha:
      b_k = 0:   |g_k / n| <= alpha l1 f_k
      b_k != 0:  g_k / n = alpha f_k (l1 sign(b_k) + (1 - l1) b_k)
    (tol 1e-12, so to about 1e-6). At alpha_max every coefficient is EXACTLY 0 (nothing has entered); the grid
    descends by one factor; the deviance ratio grows; an unpenalized covariate (penalty_factor 0) is in the model
    from the first alpha while the penalized ones are exactly 0; l1_ratio 0 has no grid."""
    var n = 40
    var p = 3
    var x = List[Float64](length=n * p, fill=0.0)
    var t = List[Float64](length=n, fill=0.0)
    var e = List[Float64](length=n, fill=1.0)
    for i in range(n):  # small-loop(the fixture's rows: a fixed pattern)
        x[i * p] = Float64(i % 5) - 2.0
        x[i * p + 1] = Float64((i * 7) % 11) / 5.0
        x[i * p + 2] = Float64((i * 3) % 4)
        t[i] = 1.0 + Float64((i * 13) % 17) + 0.5 * Float64(i % 5)
        if i % 6 == 0:
            e[i] = 0.0
    var w = List[Float64](length=n, fill=1.0)
    var codes = List[Int32](length=n, fill=Int32(0))
    var entry = List[Float64](length=1, fill=0.0)
    var factor = List[Float64](length=p, fill=1.0)
    var spec = CoxPathSpec()
    spec.n_alphas = 8
    spec.ties = COX_BRESLOW
    spec.tol = 1.0e-12
    var path = cox_path_host(_p(x), _p(t), _p(e), _p(w), I32P(unsafe_from_address=Int(codes.unsafe_ptr())), False, 1,
                             _p(entry), False, n, p, factor, List[Float64](), spec, True)
    require(path.r >= 2 and path.r <= 8, "the path's length")
    for k in range(p):  # small-loop(p)
        require(path.coef[k] == 0.0, "at alpha_max every coefficient is exactly 0, got " + String(path.coef[k]))
    require(path.n_nonzero[0] == 0.0, "nothing has entered at alpha_max")
    var m = column_moments(_p(x), n, p)
    var ones = List[Float64](length=p, fill=1.0)
    var steps = HostCoxSteps(cox_prepare(_p(x), _p(t), _p(e), _p(w), I32P(unsafe_from_address=Int(codes.unsafe_ptr())),
                                         False, _p(entry), False, n, p, 1, m[0].copy(), ones.copy()))
    var l1 = spec.l1_ratio
    for i in range(path.r):  # small-loop(the path)
        var b = List[Float64](length=p, fill=0.0)
        var entered = 0
        for k in range(p):  # small-loop(p)
            b[k] = path.coef[i * p + k]
            if b[k] != 0.0:
                entered += 1
        require(path.n_nonzero[i] == Float64(entered), "n_nonzero counts the exactly nonzero coefficients")
        var g = steps.evaluate(b, COX_BRESLOW).grad.copy()
        var alpha = path.alphas[i]
        for k in range(p):  # small-loop(p: the KKT condition of each coefficient)
            var gk = g[k] / Float64(n)
            if b[k] == 0.0:
                require(abs(gk) <= alpha * l1 + 1e-5, "KKT at alpha " + String(i) + ": a zero coefficient's gradient "
                    + String(gk) + " exceeds its threshold " + String(alpha * l1))
            else:
                var sign = 1.0 if b[k] > 0.0 else -1.0
                var want = alpha * (l1 * sign + (1.0 - l1) * b[k])
                require(abs(gk - want) <= 1e-5, "KKT at alpha " + String(i) + ": an entered coefficient's gradient "
                    + String(gk) + " is not its penalty's " + String(want))
        if i > 0:
            require(path.dev_ratio[i] >= path.dev_ratio[i - 1] - 1e-9, "the deviance ratio grows along the path")
            require(path.alphas[i] < path.alphas[i - 1], "the grid descends")
    if path.r > 2:
        require(_near(path.alphas[1] / path.alphas[0], path.alphas[2] / path.alphas[1], 1e-12),
                "the grid is geometric (coxnet.h: alpha *= factor)")
    # an unpenalized covariate: in the model from the first alpha, the penalized ones exactly 0 there
    var free: List[Float64] = [0.0, 1.0, 1.0]
    var scaled = cox_path_factor(free, p)
    require(scaled[0] == 0.0 and _near(scaled[1], 1.5, 1e-15), "penalty_factor rescaled to sum to p")
    var path2 = cox_path_host(_p(x), _p(t), _p(e), _p(w), I32P(unsafe_from_address=Int(codes.unsafe_ptr())), False, 1,
                              _p(entry), False, n, p, scaled, List[Float64](), spec, True)
    require(path2.coef[0] != 0.0 and path2.coef[1] == 0.0 and path2.coef[2] == 0.0,
            "at alpha_max only the unpenalized covariate is in the model")
    _ = len(ones)
    # native-fix3: read through their addresses by the path and prepare calls above; named after the last of them
    _ = len(x)
    _ = len(t)
    _ = len(e)
    _ = len(w)
    _ = len(codes)
    _ = len(entry)


def check_cox_path_default_tol() raises:
    """THE PATH AT ITS DEFAULT TOLERANCE, and the refusal of l1_ratio 0 (scikit-survival's words: an l1_ratio of 0
    has no alpha grid). Six alphas on the same fixed rows as `check_cox_path`; every coefficient is near 0 at
    alpha_max, the deviance ratio grows and the grid descends. (Lane faults, 2026-12-07: this body sat inside
    `check_cox_path` after the exact-L1 rewrite (7ec02504ec), redeclaring its locals, a compile error; it is its own
    check now, its last `cox_path_host` call given `plain` as the rewrite's signature asks.)"""
    var n = 40
    var p = 3
    var x = List[Float64](length=n * p, fill=0.0)
    var t = List[Float64](length=n, fill=0.0)
    var e = List[Float64](length=n, fill=1.0)
    for i in range(n):  # small-loop(the fixture's rows: a fixed pattern)
        x[i * p] = Float64(i % 5) - 2.0
        x[i * p + 1] = Float64((i * 7) % 11) / 5.0
        x[i * p + 2] = Float64((i * 3) % 4)
        t[i] = 1.0 + Float64((i * 13) % 17) + 0.5 * Float64(i % 5)
        if i % 6 == 0:
            e[i] = 0.0
    var w = List[Float64](length=n, fill=1.0)
    var codes = List[Int32](length=n, fill=Int32(0))
    var entry = List[Float64](length=1, fill=0.0)
    var factor = List[Float64](length=p, fill=1.0)
    var spec = CoxPathSpec()
    spec.n_alphas = 6
    spec.ties = COX_BRESLOW
    var path = cox_path_host(_p(x), _p(t), _p(e), _p(w), I32P(unsafe_from_address=Int(codes.unsafe_ptr())), False, 1,
                             _p(entry), False, n, p, factor, List[Float64](), spec, True)
    require(path.r == 6, "six alphas")
    for k in range(p):  # small-loop(p)
        require(abs(path.coef[k]) < 2e-2, "at alpha_max every coefficient is near 0, got " + String(path.coef[k]))
    for i in range(1, path.r):  # small-loop(the path)
        require(path.dev_ratio[i] >= path.dev_ratio[i - 1] - 1e-9, "the deviance ratio grows along the path")
        require(path.alphas[i] < path.alphas[i - 1], "the grid descends")
    spec.l1_ratio = 0.0
    var refused = False
    try:
        _ = cox_path_host(_p(x), _p(t), _p(e), _p(w), I32P(unsafe_from_address=Int(codes.unsafe_ptr())), False, 1,
                          _p(entry), False, n, p, factor, List[Float64](), spec, True)
    except err:
        refused = String(err).find("l1_ratio must be in interval ]0;1]") >= 0
    require(refused, "l1_ratio 0 has no grid")
    _ = len(codes)
    # native-fix3: read through their addresses by the path calls above; named after the last of them
    _ = len(x)
    _ = len(t)
    _ = len(e)
    _ = len(w)
    _ = len(entry)


def run_checks() raises:
    check_tv_boundaries()
    check_tv_split_invariance()
    check_tv_equals_plain()
    check_tv_robust_cluster_split()
    check_tv_concordance()
    check_timeline()
    check_long_format()
    check_path_survival()
    check_km_transform_order()
    check_combat_least_squares()
    check_combat_refusals()
    check_combat_reference()
    check_combat_reference_every_form()
    check_combat_mean_only_and_fixed_point()
    check_combat_held_out_row()
    check_combat_zero_variance_and_labels()
    check_combat_partial_confounding()
    check_ecg_compare_and_hrv()
    check_ecg_detect_and_correct()
    check_ecg_compare_rules()
    check_ecg_rr_bounds()
    check_ecg_correct_window()
    check_ecg_pt_decisions()
    check_ecg_detect_fs_scaling()
    check_cox_path()
    check_cox_path_default_tol()
