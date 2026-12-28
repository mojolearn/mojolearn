# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The survx family's native checks (lane nf-survx, 2026-12-01) against closed forms and invariants derived here.
A suite module: `run_checks()` runs every check; its one entry is checks/native_tests/survx_check.mojo (a
module with `main()` cannot be imported as a package: AGENTS.md part 6).

AALEN-JOHANSEN, durations [1, 2, 3, 4], codes [1, 2, 1, 0], unit weights: the table times 0, 1, 2, 3, 4 with at risk
4, 4, 3, 2, 1; the all-cause curve S = 1, 3/4, 1/2, 1/4, 1/4; cause 1: F = 0, 1/4, 1/4, 1/2, 1/2; cause 2:
F = 0, 0, 1/4, 1/4, 1/4; at every row F_1 + F_2 + S = 1. The variance at t = 1 is p (1 - p) / n = 3/64 (one event of
four, the binomial variance); at t = 3 the three sums are 1/192 + 1/96, 3/64 + 1/32 and -1/32: Var = 1/16.
A weight of 2 on the first subject gives the same curve as the subject written twice.
FINE-GRAY ROWS, durations [1, 2, 3, 4, 5, 6], codes [1, 2, 0, 1, 0, 1], cause 1: G = 1, 1, 3/4, 3/4, 3/8, 3/8 on
the unique times, t_max = 6, the competing subject (T = 2) is written as (0, 2], (2, 3], (3, 5], (5, 6] with weights
1, 1, 3/4, 3/8: nine rows. Without a competing event every subject is one row.
AFT: the exponential intercept-only fit is log(sum t / d) with variance 1 / d; the log-normal intercept-only fit
without censoring is the mean and the (ddof 0) standard deviation of log t; with one covariate and no censoring it is
least squares (the slope, intercept and sigma^2 = RSS / n). Weibull and log-logistic fits stop converged with a
score below 1e-6; the Weibull curve read equals exp(-exp((log t - eta) / sigma)) and S(median) = 1/2. The log-normal
tail is continuous across its pinned switch at w = 30.
AFT ANCILLARY COVARIATES: two groups with x = 0 and 1 in both parameters are two separate Weibull fits. For the two
uncensored times a / r and a r the shape's score is 1 = z tanh z with z = rho log r, so z = 1.1996786402577 and
log lambda = log a + log r log(cosh z) / z = log a + 0.4946500369 log r. Group 0 (a, r = 1, 2): log lambda =
0.3428652785, log rho = 0.5485666420; group 1 (a, r = 4, 4): 2.0720249181 and log 2 less, -0.1445805386. The slopes are the
differences, 1.7291596396 and -log 2. Without an intercept, exponential times 2, 4 at x = 1 and 1, 5 at x = 2: the score
6 u + 12 u^2 - 6 at u = e^-b is 0 at u = 1/2, b = log 2, and the information 6 u + 24 u^2 is 9.
CAUSE-SPECIFIC INCIDENCE (Aalen-Johansen, each step's transition the exponential of its hazard matrix, R survival
`survfit.coxphms`), two causes on the baseline times [1, 2] with hazards [0.2, 0.3] and [0.1, 0.4] at the mean
covariate: the all-cause steps A = 0.3 and 0.7, S = 1, exp(-0.3), exp(-1); F_1 = 0, (1 - exp(-0.3)) 0.2 / 0.3, plus
exp(-0.3) (1 - exp(-0.7)) 0.3 / 0.7 at the times 0.5, 1, 2 (and after); F_2 the same with 0.1 / 0.3 and 0.4 / 0.7;
F_1 + F_2 + S = 1 at every time. At x = 3 with beta = (1, 0.5) the steps are 0.2 e^3 + 0.1 e^1.5 = 4.47 and
0.3 e^3 + 0.4 e^1.5 = 7.82, both past 1 (where the product-limit survival 1 - A goes negative): every incidence
stays in [0, 1], never decreases, and the two sum to 1 - exp(-(A_1 + A_2)).
"""
from std.math import exp, log, sqrt
from checks.numerics import portable_exp64
from checks.native_tests.testsuite_cases import require
from survival.common import F64P, normal_quantile
from core.d64_words import dw, dv
from survx.aj import aj_fit
from survx.finegray import fg_expand
from core.d64_words import dneg
from core.tails_d64 import d_log_ndtr
from core.tails_d64 import d_mills
from survx.reads import survx_reads_host
from survx.cr_run import aj_read_words, csh_read_words
from survx.aft_run import aft_read_words
from survx.aft import (
    aft_fit, aft_param_count, AFT_WEIBULL, AFT_EXPONENTIAL, AFT_LOGNORMAL, AFT_LOGLOGISTIC, AFT_SURVIVAL,
    AFT_PERCENTILE,
)


def _near(a: Float64, b: Float64, tol: Float64) -> Bool:
    return abs(a - b) <= tol * max(1.0, abs(b))


def _p(values: List[Float64]) -> F64P:
    return F64P(unsafe_from_address=Int(values.unsafe_ptr()))


def log_q(w: Float64) -> Float64:
    """log Q(w): core/tails_d64.mojo `d_log_ndtr(-w)` on host doubles (survx's former `d_log_q`)."""
    return dv(d_log_ndtr(dneg(dw(w))))


def mills(w: Float64) -> Float64:
    """core/tails_d64.mojo `d_mills` on host doubles."""
    return dv(d_mills(dw(w)))


def aj_read(times: F64P, cif: F64P, count: Int, xs: F64P, n_x: Int, dst: F64P) raises:
    """The AJ read request on the host column: the door's request (survx/cr_run.mojo `aj_read_words`)."""
    var w = aj_read_words(Int(times), count, Int(cif), Int(xs), n_x, Int(dst))
    survx_reads_host(w.address(), w.count())
    _ = w^  # the request words outlive the call (Mojo frees a local at its last named use)


def aft_predict(kind: Int, read_kind: Int, q: Float64, x: F64P, m: Int, p: Int, params: F64P, log_scale: Float64,
                times: F64P, nt: Int, dst: F64P) raises:
    """The AFT read request on the host column: the door's request (survx/aft_run.mojo `aft_read_words`, with the
    door's percentile eps and parameter count)."""
    var w = aft_read_words(kind, read_kind, q, m, p, nt, log_scale, Int(x), Int(params), aft_param_count(kind, p),
                           Int(times), Int(dst))
    survx_reads_host(w.address(), w.count())
    _ = w^  # the request words outlive the call (Mojo frees a local at its last named use)


def csh_predict(x: F64P, m: Int, p: Int, mean: F64P, params: F64P, k_count: Int, which: Int, base_t: F64P,
                u_count: Int, hazard: F64P, times: F64P, nt: Int, dst: F64P) raises:
    """The cause-specific read request on the host column: the door's request (survx/cr_run.mojo `csh_read_words`;
    one cause, so nt x m words)."""
    var w = csh_read_words(m, p, nt, k_count, which, u_count, Int(x), Int(mean), Int(params), Int(base_t), Int(hazard),
                           Int(times), Int(dst))
    survx_reads_host(w.address(), w.count())
    _ = w^  # the request words outlive the call (Mojo frees a local at its last named use)


def check_aj_closed_form() raises:
    var dur: List[Float64] = [1.0, 2.0, 3.0, 4.0]
    var codes: List[Float64] = [1.0, 2.0, 1.0, 0.0]
    var wt: List[Float64] = [1.0, 1.0, 1.0, 1.0]
    var none: List[Float64] = [0.0]
    var f1 = aj_fit(_p(dur), _p(codes), _p(wt), _p(none), 4, False, 1.0, _p(none), 0, 0.05)
    var f2 = aj_fit(_p(dur), _p(codes), _p(wt), _p(none), 4, False, 2.0, _p(none), 0, 0.05)
    var times: List[Float64] = [0.0, 1.0, 2.0, 3.0, 4.0]
    var risk: List[Float64] = [4.0, 4.0, 3.0, 2.0, 1.0]
    var surv: List[Float64] = [1.0, 0.75, 0.5, 0.25, 0.25]
    var cif1: List[Float64] = [0.0, 0.25, 0.25, 0.5, 0.5]
    var cif2: List[Float64] = [0.0, 0.0, 0.25, 0.25, 0.25]
    require(len(f1.timeline) == 5 and f1.table.count() == 5, "five table rows")
    for j in range(5):
        require(f1.timeline[j] == times[j], "AJ time " + String(j))
        require(f1.table.at_risk[j] == risk[j], "AJ at risk " + String(j))
        require(_near(f1.cif[j], cif1[j], 1e-14), "AJ F1 " + String(j) + " " + String(f1.cif[j]))
        require(_near(f2.cif[j], cif2[j], 1e-14), "AJ F2 " + String(j) + " " + String(f2.cif[j]))
        require(_near(f1.cif[j] + f2.cif[j] + surv[j], 1.0, 1e-14), "AJ F1 + F2 + S = 1 at " + String(j))
    require(f1.observed_k[1] == 1.0 and f1.observed_k[2] == 0.0 and f1.observed_k[3] == 1.0, "AJ cause counts")
    require(f1.variance[0] == 0.0, "AJ variance 0 before any event")
    require(_near(f1.variance[1], 3.0 / 64.0, 1e-12), "AJ variance at t=1 " + String(f1.variance[1]))
    require(_near(f1.variance[3], 1.0 / 16.0, 1e-12), "AJ variance at t=3 " + String(f1.variance[3]))
    # the log(-log) band at t = 1 on the host libm
    var z = normal_quantile(0.975)
    var f = 0.25
    var r = z * sqrt(3.0 / 64.0) / (f * log(f))
    require(_near(f1.lower[1], exp(exp(-r) * log(f)), 1e-12), "AJ lower band")
    require(_near(f1.upper[1], exp(exp(r) * log(f)), 1e-12), "AJ upper band")
    require(f1.lower[1] < 0.25 and f1.upper[1] > 0.25, "AJ band around F")
    require(f1.lower[0] == 0.0 and f1.upper[0] == 0.0, "AJ band [0, 0] where F = 0")
    # a caller's timeline and the step read
    var tl: List[Float64] = [0.5, 2.5, 10.0]
    var ft = aj_fit(_p(dur), _p(codes), _p(wt), _p(none), 4, False, 1.0, _p(tl), 3, 0.05)
    _ = codes^
    _ = dur^
    _ = none^
    _ = wt^
    require(ft.cif[0] == 0.0 and _near(ft.cif[1], 0.25, 1e-14) and _near(ft.cif[2], 0.5, 1e-14), "AJ timeline")
    var out = List[Float64](length=3, fill=-1.0)
    aj_read(_p(f1.timeline), _p(f1.cif), 5, _p(tl), 3, _p(out))
    _ = tl^
    _ = len(f1.timeline)  # the fit's timeline and curve outlive the read that takes their addresses
    _ = len(f1.cif)
    require(out[0] == 0.0 and _near(out[1], 0.25, 1e-14) and _near(out[2], 0.5, 1e-14), "AJ read")


def check_aj_weights_are_copies() raises:
    var dur: List[Float64] = [1.0, 2.0, 3.0, 4.0]
    var codes: List[Float64] = [1.0, 2.0, 1.0, 0.0]
    var wt: List[Float64] = [2.0, 1.0, 1.0, 1.0]
    var dur2: List[Float64] = [1.0, 1.0, 2.0, 3.0, 4.0]
    var codes2: List[Float64] = [1.0, 1.0, 2.0, 1.0, 0.0]
    var wt2: List[Float64] = [1.0, 1.0, 1.0, 1.0, 1.0]
    var none: List[Float64] = [0.0]
    var a = aj_fit(_p(dur), _p(codes), _p(wt), _p(none), 4, False, 1.0, _p(none), 0, 0.05)
    _ = codes^
    _ = dur^
    _ = wt^
    var b = aj_fit(_p(dur2), _p(codes2), _p(wt2), _p(none), 5, False, 1.0, _p(none), 0, 0.05)
    _ = codes2^
    _ = dur2^
    _ = none^
    _ = wt2^
    require(len(a.cif) == len(b.cif), "AJ weighted rows")
    for j in range(len(a.cif)):
        require(_near(a.cif[j], b.cif[j], 1e-15), "AJ weight 2 = two copies at " + String(j))
        require(_near(a.variance[j], b.variance[j], 1e-13), "AJ weighted variance at " + String(j))


def check_fg_rows() raises:
    var dur: List[Float64] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    var codes: List[Float64] = [1.0, 2.0, 0.0, 1.0, 0.0, 1.0]
    var wt: List[Float64] = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    var x: List[Float64] = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    var rows = fg_expand(_p(dur), _p(codes), _p(wt), _p(x), 6, 1, 1.0)
    _ = codes^
    require(rows.count == 9, "FG nine rows, got " + String(rows.count))
    require(rows.t_max == 6.0 and rows.jumps == 2, "FG t_max and the censoring jumps")
    # subject 0: (0, 1] with its event; subject 1: four rows from row 1
    require(rows.start[0] == 0.0 and rows.stop[0] == 1.0 and rows.status[0] == 1.0, "FG subject 0")
    var starts: List[Float64] = [0.0, 2.0, 3.0, 5.0]
    var stops: List[Float64] = [2.0, 3.0, 5.0, 6.0]
    var weights: List[Float64] = [1.0, 1.0, 0.75, 0.375]
    for j in range(4):
        require(rows.subject[1 + j] == 1.0, "FG subject 1 row " + String(j))
        require(rows.start[1 + j] == starts[j] and rows.stop[1 + j] == stops[j], "FG interval " + String(j))
        require(rows.status[1 + j] == 0.0, "FG competing rows carry no event")
        require(_near(rows.weight[1 + j], weights[j], 1e-14), "FG weight " + String(j) + " " + String(rows.weight[1 + j]))
        require(rows.x[1 + j] == 0.2, "FG covariates copied")
    require(rows.status[6] == 1.0 and rows.stop[6] == 4.0, "FG subject 3's event")
    # no competing event: one row per subject, unchanged
    var plain: List[Float64] = [1.0, 0.0, 0.0, 1.0, 0.0, 1.0]
    var one = fg_expand(_p(dur), _p(plain), _p(wt), _p(x), 6, 1, 1.0)
    _ = plain^
    _ = wt^
    _ = x^
    require(one.count == 6, "FG one row per subject without competing events")
    for i in range(6):
        require(one.weight[i] == 1.0 and one.start[i] == 0.0 and one.stop[i] == dur[i], "FG plain row " + String(i))


def check_aft_closed_forms() raises:
    var none: List[Float64] = [0.0]
    var ones4: List[Float64] = [1.0, 1.0, 1.0, 1.0]
    # exponential, intercept only, one censored: log(sum t / d), variance 1 / d
    var t: List[Float64] = [1.0, 2.0, 3.0, 4.0]
    var ev: List[Float64] = [1.0, 1.0, 0.0, 1.0]
    var e = aft_fit(AFT_EXPONENTIAL, _p(none), 4, 0, _p(t), _p(ev), _p(ones4), 0.0, 1e-9, 1e-12, 200, "check")
    _ = ev^
    _ = t^
    require(e.converged, "exponential converged")
    require(_near(e.params[0], log(10.0 / 3.0), 1e-9), "exponential intercept " + String(e.params[0]))
    require(_near(e.variance[0], 1.0 / 3.0, 1e-6), "exponential variance " + String(e.variance[0]))
    # log-normal, intercept only, no censoring: the mean and ddof-0 standard deviation of log t
    var t2: List[Float64] = [1.0, 2.0, 4.0, 8.0]
    var ln = aft_fit(AFT_LOGNORMAL, _p(none), 4, 0, _p(t2), _p(ones4), _p(ones4), 0.0, 1e-9, 1e-12, 200, "check")
    _ = none^
    _ = t2^
    var l2 = log(2.0)
    require(_near(ln.params[0], 1.5 * l2, 1e-8), "log-normal mu " + String(ln.params[0]))
    require(_near(ln.params[1], 0.5 * log(1.25 * l2 * l2), 1e-8), "log-normal log sigma " + String(ln.params[1]))
    # log-normal with one covariate, no censoring: least squares
    var xs: List[Float64] = [0.0, 1.0, 2.0, 3.0]
    var noise: List[Float64] = [0.1, -0.1, -0.1, 0.1]
    var t3 = List[Float64](length=4, fill=0.0)
    var y = List[Float64](length=4, fill=0.0)
    for i in range(4):
        t3[i] = exp(1.0 + 0.5 * xs[i] + noise[i])
        y[i] = log(t3[i])
    var xbar = 1.5
    var ybar = (y[0] + y[1] + y[2] + y[3]) / 4.0
    var sxy = 0.0
    var sxx = 0.0
    for i in range(4):
        sxy += (xs[i] - xbar) * (y[i] - ybar)
        sxx += (xs[i] - xbar) * (xs[i] - xbar)
    var slope = sxy / sxx
    var icpt = ybar - slope * xbar
    var rss = 0.0
    for i in range(4):
        var r = y[i] - icpt - slope * xs[i]
        rss += r * r
    var reg = aft_fit(AFT_LOGNORMAL, _p(xs), 4, 1, _p(t3), _p(ones4), _p(ones4), 0.0, 1e-10, 1e-14, 200, "check")
    _ = ones4^
    _ = t3^
    _ = xs^
    require(_near(reg.params[0], slope, 1e-7), "log-normal slope " + String(reg.params[0]))
    require(_near(reg.params[1], icpt, 1e-7), "log-normal intercept " + String(reg.params[1]))
    require(_near(reg.params[2], 0.5 * log(rss / 4.0), 1e-7), "log-normal sigma " + String(reg.params[2]))


def check_aft_weibull_loglogistic() raises:
    var x: List[Float64] = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]
    var t: List[Float64] = [1.2, 0.9, 2.5, 1.8, 4.1, 3.0, 7.5, 5.2]
    var ev: List[Float64] = [1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0]
    var w = List[Float64](length=8, fill=1.0)
    var wb = aft_fit(AFT_WEIBULL, _p(x), 8, 1, _p(t), _p(ev), _p(w), 0.0, 1e-9, 1e-12, 200, "check")
    require(wb.converged, "Weibull converged")
    for k in range(len(wb.grad)):
        require(abs(wb.grad[k]) < 1e-6, "Weibull score " + String(k) + " " + String(wb.grad[k]))
    require(wb.params[0] > 0.0, "Weibull: longer times with x, a positive slope")
    var ll = aft_fit(AFT_LOGLOGISTIC, _p(x), 8, 1, _p(t), _p(ev), _p(w), 0.0, 1e-9, 1e-12, 200, "check")
    _ = ev^
    _ = t^
    _ = w^
    _ = x^
    require(ll.converged, "log-logistic converged")
    for k in range(len(ll.grad)):
        require(abs(ll.grad[k]) < 1e-6, "log-logistic score " + String(k))
    # the Weibull curve and median against the formula (host libm)
    var row: List[Float64] = [1.0]
    var times: List[Float64] = [0.5, 2.0, 6.0]
    var s = List[Float64](length=3, fill=0.0)
    var log_scale = -wb.params[2]  # the published coefficient is log rho = -log sigma
    aft_predict(AFT_WEIBULL, AFT_SURVIVAL, 0.5, _p(row), 1, 1, _p(wb.params), log_scale, _p(times), 3, _p(s))
    var eta = wb.params[1] + wb.params[0]
    var sigma = exp(log_scale)
    for c in range(3):
        var want = exp(-exp((log(times[c]) - eta) / sigma))
        require(_near(s[c], want, 1e-12), "Weibull S at " + String(times[c]))
    var med = List[Float64](length=1, fill=0.0)
    aft_predict(AFT_WEIBULL, AFT_PERCENTILE, 0.5, _p(row), 1, 1, _p(wb.params), log_scale, _p(times), 0, _p(med))
    _ = row^
    _ = times^
    _ = len(wb.params)  # the fit's parameters outlive the read that takes their address
    require(_near(exp(-exp((log(med[0]) - eta) / sigma)), 0.5, 1e-12), "Weibull S(median) = 1/2")


def check_aft_ancillary() raises:
    """Module docstring AFT ANCILLARY COVARIATES."""
    var x: List[Float64] = [0.0, 0.0, 1.0, 1.0]
    var t: List[Float64] = [0.5, 2.0, 1.0, 16.0]
    var ones: List[Float64] = [1.0, 1.0, 1.0, 1.0]
    var fit = aft_fit(AFT_WEIBULL, _p(x), 4, 1, _p(t), _p(ones), _p(ones), 0.0, 1e-10, 1e-14, 200, "check",
                      0, Int(x.unsafe_ptr()), 1, True)
    _ = len(x)
    _ = len(t)
    require(fit.converged and len(fit.params) == 4, "Weibull with ancillary covariates converged")
    require(_near(fit.params[0], 1.7291596396, 1e-7), "lambda_ slope " + String(fit.params[0]))
    require(_near(fit.params[1], 0.3428652785, 1e-7), "lambda_ intercept " + String(fit.params[1]))
    require(_near(fit.params[2], -log(2.0), 1e-7), "rho_ slope " + String(fit.params[2]))
    require(_near(fit.params[3], 0.5485666420, 1e-7), "rho_ intercept " + String(fit.params[3]))
    # no intercept: b = log 2, variance 1 / 9
    var x2: List[Float64] = [1.0, 1.0, 2.0, 2.0]
    var t2: List[Float64] = [2.0, 4.0, 1.0, 5.0]
    var e = aft_fit(AFT_EXPONENTIAL, _p(x2), 4, 1, _p(t2), _p(ones), _p(ones), 0.0, 1e-10, 1e-14, 200, "check",
                    0, 0, 0, False)
    _ = x2^
    _ = t2^
    _ = ones^
    require(e.converged and len(e.params) == 1, "exponential without an intercept converged")
    require(_near(e.params[0], log(2.0), 1e-8), "exponential slope without an intercept " + String(e.params[0]))
    require(_near(e.variance[0], 1.0 / 9.0, 1e-6), "its variance " + String(e.variance[0]))


def check_normal_tail() raises:
    require(_near(log_q(0.0), log(0.5), 1e-14), "log Q(0)")
    require(_near(mills(0.0), 0.7978845608028654, 1e-13), "m(0)")
    var below = log_q(29.999999)
    var above = log_q(30.000001)
    require(below > above and _near(below, above, 1e-6), "log Q continuous at the switch")
    # the inverse Mills ratio's slope is m (m - w), about 1.001 at 30, so m(30.000001) - m(29.999999) is 2.0e-6 by the
    # function itself, past any continuity tolerance (the old pair, 29.999999 / 30.000001 at 1e-9 relative, failed on
    # that slope); the branches meet at 30.0 (the series takes w > 30 only) and the next double above it, 3.6e-15
    # apart, where the function moves by 3.6e-15 and the two forms (phi / Q against w / the five-term series, whose
    # next term is 945 / 30^10 = 1.6e-12 relative) must agree to 1e-9
    var at_switch = 30.0
    var past_switch = 30.000000000000004  # the double after 30.0 (30 + 2^-48)
    require(past_switch > at_switch, "the double above the switch")
    require(_near(mills(at_switch), mills(past_switch), 1e-9), "m continuous at the switch")
    # each form against the value itself (lane audit-o2: continuity alone passes two forms wrong alike): m(w) from
    # the continued fraction Q / phi = 1 / (w + 1 / (w + 2 / (w + 3 / ...))), 3000 terms in 50-digit decimals
    # (Python's decimal, offline), on the phi / Q side (10, 30) and the series side (the double above 30, 40); 1e-11
    # relative covers the series' truncation (945 / w^10: 1.6e-12 at 30) and a few roundings of the float64 forms
    require(_near(mills(10.0), 10.098093233962512, 1e-11), "m(10) (phi / Q)")
    require(_near(mills(at_switch), 30.033259667433677, 1e-11), "m(30) (phi / Q)")
    require(_near(mills(past_switch), 30.033259667433677, 1e-11), "m(30+) (the series)")
    require(_near(mills(40.0), 40.02496884720726, 1e-11), "m(40) (the series)")
    require(_near(log_q(-3.0), log(1.0 - 0.0013498980316301), 1e-12), "log Q(-3)")


def _csh_split(h1: List[Float64], h2: List[Float64], r1: Float64, r2: Float64, which: Int) -> List[Float64]:
    """The split form worked from its definition (module docstring) on two baseline times: the incidence of cause
    `which` (0 or 1) after each time, [F(u_1), F(u_2)]."""
    var s = 1.0
    var f = 0.0
    var res = List[Float64](capacity=2)
    for u in range(2):
        var a1 = h1[u] * r1
        var a2 = h2[u] * r2
        var step = a1 + a2
        var stay = portable_exp64(-step)
        f += s * (1.0 - stay) * ((a1 if which == 0 else a2) / step)
        s *= stay
        res.append(f)
    return res^


def check_csh_two_causes() raises:
    var x: List[Float64] = [0.0]
    var mean: List[Float64] = [0.0]
    var params: List[Float64] = [0.7, -0.2]  # K x p, irrelevant at the mean covariate
    var base_t: List[Float64] = [1.0, 2.0]
    var hazard: List[Float64] = [0.2, 0.3, 0.1, 0.4]  # K x U
    var times: List[Float64] = [0.5, 1.0, 2.0, 9.0]
    var got1 = List[Float64](length=4, fill=-1.0)
    var got2 = List[Float64](length=4, fill=-1.0)
    csh_predict(_p(x), 1, 1, _p(mean), _p(params), 2, 0, _p(base_t), 2, _p(hazard), _p(times), 4, _p(got1))
    csh_predict(_p(x), 1, 1, _p(mean), _p(params), 2, 1, _p(base_t), 2, _p(hazard), _p(times), 4, _p(got2))
    # a large linear predictor: x = 3, beta = (1, 0.5), so both steps exceed 1
    var xb: List[Float64] = [3.0]
    var pb: List[Float64] = [1.0, 0.5]
    var big = List[Float64](length=4, fill=-1.0)
    var big2 = List[Float64](length=4, fill=-1.0)
    csh_predict(_p(xb), 1, 1, _p(mean), _p(pb), 2, 0, _p(base_t), 2, _p(hazard), _p(times), 4, _p(big))
    csh_predict(_p(xb), 1, 1, _p(mean), _p(pb), 2, 1, _p(base_t), 2, _p(hazard), _p(times), 4, _p(big2))
    _ = base_t^
    _ = hazard^
    _ = mean^
    _ = params^
    _ = times^
    _ = x^
    _ = xb^
    _ = pb^
    var h1: List[Float64] = [0.2, 0.3]
    var h2: List[Float64] = [0.1, 0.4]
    var f1 = _csh_split(h1, h2, 1.0, 1.0, 0)
    var f2 = _csh_split(h1, h2, 1.0, 1.0, 1)
    var surv: List[Float64] = [1.0, portable_exp64(-0.3), portable_exp64(-1.0), portable_exp64(-1.0)]
    # every message carries the four words and the wants (nfix 2026-12-06: the Linux run of 77389f4a07 failed "CS F_1
    # after the last time" with no value, while the product body and this reference agree term for term by reading)
    var said = (" got F_1 " + String(got1[0]) + ", " + String(got1[1]) + ", " + String(got1[2]) + ", "
                + String(got1[3]) + "; F_2 " + String(got2[0]) + ", " + String(got2[1]) + ", " + String(got2[2]) + ", "
                + String(got2[3]) + "; want F_1 0, " + String(f1[0]) + ", " + String(f1[1]) + ", " + String(f1[1])
                + "; F_2 0, " + String(f2[0]) + ", " + String(f2[1]) + ", " + String(f2[1]))
    # native-fix2 (2026-12-08): the reference's exp is checks/numerics.mojo `portable_exp64` (Cephes, ~1 ulp), not the
    # std exp: with the std exp the reference's F_1 after the last time was 0.33261875838330307, 4.4e-14 off, while
    # the kernel's 0.3326187583832586 equals the value worked by hand from e^-0.3 = 0.740818220681717866 and e^-0.7 =
    # 0.496585303791409515: (1 - e^-0.3) 2 / 3 + e^-0.3 (1 - e^-0.7) 3 / 7 = 0.33261875838325871 (anchored below,
    # independent of any exp in this file)
    require(_near(got1[2], 0.33261875838325871, 1e-14), "CS F_1 after the last time, worked by hand:" + said)
    require(got1[0] == 0.0 and got2[0] == 0.0, "CS before the first time:" + said)
    require(_near(got1[1], f1[0], 1e-14) and _near(got2[1], f2[0], 1e-14), "CS at the first time:" + said)
    require(_near(got1[2], f1[1], 1e-14) and _near(got1[3], f1[1], 1e-14), "CS F_1 after the last time:" + said)
    require(_near(got2[2], f2[1], 1e-14) and _near(got2[3], f2[1], 1e-14), "CS F_2 after the last time:" + said)
    for j in range(4):
        require(_near(got1[j] + got2[j] + surv[j], 1.0, 1e-14), "CS F_1 + F_2 + S = 1 at " + String(j))
    # the large linear predictor: the definition's values, and a probability at every time
    var r1 = portable_exp64(3.0)
    var r2 = portable_exp64(1.5)
    var g1 = _csh_split(h1, h2, r1, r2, 0)
    var g2 = _csh_split(h1, h2, r1, r2, 1)
    require(big[0] == 0.0 and big2[0] == 0.0, "CS large x . beta before the first time")
    require(_near(big[1], g1[0], 1e-14) and _near(big2[1], g2[0], 1e-14), "CS large x . beta at the first time")
    require(_near(big[3], g1[1], 1e-14) and _near(big2[3], g2[1], 1e-14), "CS large x . beta after the last time")
    var a_all = (0.2 + 0.3) * r1 + (0.1 + 0.4) * r2
    require(_near(big[3] + big2[3], 1.0 - portable_exp64(-a_all), 1e-14), "CS large x . beta: F_1 + F_2 = 1 - S")
    for j in range(4):
        require(big[j] >= 0.0 and big2[j] >= 0.0, "CS large x . beta: incidence >= 0 at " + String(j))
        require(big[j] + big2[j] <= 1.0, "CS large x . beta: F_1 + F_2 <= 1 at " + String(j))
        if j > 0:
            require(big[j] >= big[j - 1] and big2[j] >= big2[j - 1], "CS large x . beta: monotone at " + String(j))


def run_checks() raises:
    check_aj_closed_form()
    check_aj_weights_are_copies()
    check_fg_rows()
    check_aft_closed_forms()
    check_aft_weibull_loglogistic()
    check_aft_ancillary()
    check_normal_tail()
    check_csh_two_causes()
