# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The survival functions' host code (lane survival-1, 2026-11-29; survival/km.mojo, survival/logrank.mojo) against
hand-computed values.

Kaplan-Meier, durations [1, 2, 2, 3, 5], events [1, 1, 0, 1, 0]: the table times 0, 1, 2, 3, 5 with at risk
5, 5, 4, 2, 1; S = 1, 4/5, 3/5, 3/10, 3/10; Greenwood sums 0, 1/20, 1/20 + 1/12, + 1/2 = 19/30; the median 3. The
log-log band is checked against the formula on the host libm (exp, log, sqrt) at 1e-12.
Left truncation, durations [3, 4, 5], entries [0, 2, 4], all events: times 0, 2, 3, 4, 5, at risk 1, 2, 2, 2, 1,
S = 1, 1, 1/2, 1/4, 0 (every subject at risk at 5 has the event: S = 0, the band [0, 0]).
Log-rank, A = [1, 3], B = [2, 4], all events: Z_A = 1/2 - 1/3 + 1/2 = 2/3, V = 1/4 + 2/9 + 1/4 = 13/18, statistic
8/13; Wilcoxon (w = N): Z = 2, V = 7, statistic 4/7; Peto (w = 4/5, 3/5, 2/5, 1/5): Z = 2/5, V = 7/25, statistic 4/7;
Fleming-Harrington p = 1, q = 0 (w = S(t-) = 1, 3/4, 1/2, 1/4): Z = 1/2, V = 7/16, statistic 4/7.
Three groups [1], [2], [3], all events: Z' = (2/3, 1/6), V' = [[2/9, -1/9], [-1/9, 17/36]], statistic 13/5, two
degrees of freedom, p = exp(-13/10). The tails are float64 since lane survival-2 (core/tails64.mojo): the p-values hold to 1e-12.
"""
from std.math import exp, log, sqrt
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from core.normal_dist_helpers_run import normal_cdf64
from survival.common import F64P, I32P, normal_quantile
from core.tails64 import chi2_sf
from survival.km import km_fit, km_at, km_table_rows, KM_CI_LOGLOG, KM_AT_SURVIVAL, KM_AT_PERCENTILE, KM_AT_RISK_COUNTS
from survival.logrank import logrank, LR_LOGRANK, LR_WILCOXON, LR_PETO, LR_FLEMING_HARRINGTON


def _near(a: Float64, b: Float64, tol: Float64) -> Bool:
    return abs(a - b) <= tol * max(1.0, abs(b))


def _p(values: List[Float64]) -> F64P:
    return F64P(unsafe_from_address=Int(values.unsafe_ptr()))


def test_normal_quantile() raises:
    require(_near(normal_quantile(0.975), 1.959963984540054, 1e-12), "z(0.975)")


def test_km_estimate_and_band() raises:
    var dur: List[Float64] = [1.0, 2.0, 2.0, 3.0, 5.0]
    var ev: List[Float64] = [1.0, 1.0, 0.0, 1.0, 0.0]
    var wt: List[Float64] = [1.0, 1.0, 1.0, 1.0, 1.0]
    var none: List[Float64] = [0.0]
    var fit = km_fit(_p(dur), _p(ev), _p(wt), _p(none), 5, False, _p(none), 0, 0.05, KM_CI_LOGLOG)
    var times: List[Float64] = [0.0, 1.0, 2.0, 3.0, 5.0]
    var risk: List[Float64] = [5.0, 5.0, 4.0, 2.0, 1.0]
    var surv: List[Float64] = [1.0, 0.8, 0.6, 0.3, 0.3]
    var green: List[Float64] = [0.0, 0.05, 0.05 + 1.0 / 12.0, 19.0 / 30.0, 19.0 / 30.0]
    require(len(fit.timeline) == 5 and fit.table.count() == 5, "five table rows")
    for j in range(5):
        require(fit.timeline[j] == times[j], "time " + String(j))
        require(fit.table.at_risk[j] == risk[j], "at risk " + String(j))
        require(_near(fit.survival[j], surv[j], 1e-14), "S " + String(j) + " " + String(fit.survival[j]))
        require(_near(fit.variance[j], green[j], 1e-14), "Greenwood " + String(j))
    require(fit.table.censored[2] == 1.0 and fit.table.censored[4] == 1.0, "the censored rows")
    require(fit.table.entrance[0] == 5.0, "every subject enters at 0")
    require(fit.median == 3.0, "median " + String(fit.median))
    require(fit.band[2 * (0)] == 1.0 and fit.band[2 * (0) + 1] == 1.0, "the band is [1, 1] where S = 1")
    var z = 1.959963984540054
    for j in range(1, 5):
        var v = log(surv[j])
        var shift = z * sqrt(green[j]) / v
        var lo = exp(-exp(log(-v) - shift))
        var hi = exp(-exp(log(-v) + shift))
        require(_near(fit.band[2 * (j)], lo, 1e-12), "lower " + String(j))
        require(_near(fit.band[2 * (j) + 1], hi, 1e-12), "upper " + String(j))
        require(fit.band[2 * (j)] < fit.survival[j] and fit.survival[j] < fit.band[2 * (j) + 1], "band around S " + String(j))
    # reads: the step, a percentile, the at-risk counts
    var xs: List[Float64] = [0.5, 2.5, 10.0]
    var out_values: List[Float64] = [0.0, 0.0, 0.0]
    km_at(KM_AT_SURVIVAL, _p(fit.timeline), _p(fit.survival), 5, False, _p(xs), 3, _p(out_values), _p(none), 0)
    require(out_values[0] == 1.0 and _near(out_values[1], 0.6, 1e-14) and _near(out_values[2], 0.3, 1e-14), "step reads")
    var ps: List[Float64] = [0.7, 0.2]
    var tq: List[Float64] = [0.0, 0.0]
    km_at(KM_AT_PERCENTILE, _p(fit.timeline), _p(fit.survival), 5, False, _p(ps), 2, _p(tq), _p(none), 0)
    require(tq[0] == 2.0, "the 0.7 percentile is 2")
    require(tq[1] > 1e300, "the curve never reaches 0.2: inf")
    var rows = km_table_rows(fit.table)
    var at: List[Float64] = [2.0]
    var counts: List[Float64] = [0.0, 0.0, 0.0]
    km_at(KM_AT_RISK_COUNTS, _p(fit.timeline), _p(fit.survival), 5, False, _p(at), 1, _p(counts), _p(rows), 5)
    require(counts[0] == 2.0 and counts[1] == 1.0 and counts[2] == 2.0, "at risk 2, censored 1, observed 2 at t = 2")
    _ = fit^
    # _p carries an address: each input stays alive past the calls that read it
    _ = dur^
    _ = ev^
    _ = wt^
    _ = none^
    _ = xs^
    _ = ps^
    _ = at^
    _ = rows^


def test_km_left_truncation() raises:
    var dur: List[Float64] = [3.0, 4.0, 5.0]
    var ev: List[Float64] = [1.0, 1.0, 1.0]
    var wt: List[Float64] = [1.0, 1.0, 1.0]
    var entry: List[Float64] = [0.0, 2.0, 4.0]
    var none: List[Float64] = [0.0]
    var fit = km_fit(_p(dur), _p(ev), _p(wt), _p(entry), 3, True, _p(none), 0, 0.05, KM_CI_LOGLOG)
    var times: List[Float64] = [0.0, 2.0, 3.0, 4.0, 5.0]
    var risk: List[Float64] = [1.0, 2.0, 2.0, 2.0, 1.0]
    # lifelines 0.30.3 utils/__init__.py:873-881: the subject entering at 4 is not in the population of the death
    # at 4 (population 2 - 1 = 1, one death: S = 0 from there; it was 0.25 before api-gaps-tab)
    var surv: List[Float64] = [1.0, 1.0, 0.5, 0.0, 0.0]
    require(fit.table.count() == 5, "five table rows")
    for j in range(5):
        require(fit.timeline[j] == times[j], "time " + String(j))
        require(fit.table.at_risk[j] == risk[j], "at risk " + String(j))
        require(_near(fit.survival[j], surv[j], 1e-14), "S " + String(j))
    require(fit.band[2 * (4)] == 0.0 and fit.band[2 * (4) + 1] == 0.0, "the band is [0, 0] where S = 0")
    # (no median assertion here: S(3) = exp(log 1 - log 2) is 1/2 within an ulp, on either side of the threshold)
    _ = fit^
    _ = dur^
    _ = ev^
    _ = wt^
    _ = entry^
    _ = none^


def _two(weighting: Int, p: Float64, q: Float64) raises -> Float64:
    var dur: List[Float64] = [1.0, 3.0, 2.0, 4.0]
    var ev: List[Float64] = [1.0, 1.0, 1.0, 1.0]
    var wt: List[Float64] = [1.0, 1.0, 1.0, 1.0]
    var codes: List[Int32] = [0, 0, 1, 1]
    var r = logrank(_p(dur), _p(ev), _p(wt), I32P(unsafe_from_address=Int(codes.unsafe_ptr())), 4, 2, -1.0,
                    weighting, p, q)
    require(r.dof == 1, "one degree of freedom")
    var tail = 2.0 * (1.0 - normal_cdf64(sqrt(r.statistic)))
    require(_near(r.p_value, tail, 1e-12), "the chi-square tail of one degree is the normal two-sided tail")
    _ = dur^
    _ = ev^
    _ = wt^
    _ = codes^
    return r.statistic


def test_logrank_two_groups() raises:
    require(_near(_two(LR_LOGRANK, 0.0, 0.0), 8.0 / 13.0, 1e-14), "log-rank 8/13")
    require(_near(_two(LR_WILCOXON, 0.0, 0.0), 4.0 / 7.0, 1e-14), "Wilcoxon 4/7")
    require(_near(_two(LR_PETO, 0.0, 0.0), 4.0 / 7.0, 1e-14), "Peto 4/7")
    require(_near(_two(LR_FLEMING_HARRINGTON, 1.0, 0.0), 4.0 / 7.0, 1e-14), "Fleming-Harrington 4/7")


def test_logrank_three_groups() raises:
    var dur: List[Float64] = [1.0, 2.0, 3.0]
    var ev: List[Float64] = [1.0, 1.0, 1.0]
    var wt: List[Float64] = [1.0, 1.0, 1.0]
    var codes: List[Int32] = [0, 1, 2]
    var r = logrank(_p(dur), _p(ev), _p(wt), I32P(unsafe_from_address=Int(codes.unsafe_ptr())), 3, 3, -1.0,
                    LR_LOGRANK, 0.0, 0.0)
    require(r.dof == 2, "two degrees of freedom")
    require(_near(r.statistic, 2.6, 1e-14), "statistic 13/5, got " + String(r.statistic))
    require(_near(r.p_value, exp(-1.3), 1e-12), "p = exp(-13/10)")
    require(chi2_sf(0.0, 3) == 1.0, "the tail at 0 is 1")
    _ = dur^
    _ = ev^
    _ = wt^
    _ = codes^


def test_blocked_scans_many_times() raises:
    """Lane devices-gaps-a: the blocked scans (survival/common.mojo, chunks of SURV_SCAN_CHUNK unique times) over
    5000 distinct times, so the scans cross two chunk boundaries. Kaplan-Meier, unit weights, every third subject
    censored: the at-risk counts are exact integers (n - s at table row s, the birth row 0 included), S is the
    product of (1 - 1 / at risk) over the events, the Greenwood sum the sum of 1 / (at (at - 1)), against a direct
    float64 pass at 1e-12 relative. Log-rank of two interleaved groups (every subject an event): the logrank,
    Wilcoxon and Peto statistics against a direct pass over the times at 1e-10 relative."""
    var n = 5000
    var dur = List[Float64](length=n, fill=0.0)
    var ev = List[Float64](length=n, fill=1.0)
    var wt = List[Float64](length=n, fill=1.0)
    for i in range(n):  # small-loop: the fixture
        dur[i] = Float64(i + 1)
        if i % 3 == 2:
            ev[i] = 0.0
    var none: List[Float64] = [0.0]
    var fit = km_fit(_p(dur), _p(ev), _p(wt), _p(none), n, False, _p(none), 0, 0.05, KM_CI_LOGLOG)
    require(fit.table.count() == n + 1, "n + 1 table rows (the birth time first)")
    var s = 1.0
    var g = 0.0
    for r in range(n + 1):  # small-loop: the rows
        var at = Float64(n - r + 1) if r > 0 else Float64(n)
        require(fit.table.at_risk[r] == at, "at risk " + String(r) + ": " + String(fit.table.at_risk[r]))
        if r > 0 and ev[r - 1] != 0.0 and at > 1.0:
            s *= 1.0 - 1.0 / at
            g += 1.0 / (at * (at - 1.0))
        if r > 0 and ev[r - 1] != 0.0 and at <= 1.0:
            s = 0.0
        if s > 0.0:
            require(abs(fit.survival[r] - s) <= 1e-12 * s, "S " + String(r))
            require(abs(fit.variance[r] - g) <= 1e-12 * max(g, 1e-300), "Greenwood " + String(r))
    var codes = List[Int32](length=n, fill=Int32(0))
    var all_ev = List[Float64](length=n, fill=1.0)
    for i in range(n):  # small-loop: the fixture
        codes[i] = Int32(i % 2)
    for w in range(3):  # small-loop: logrank, Wilcoxon, Peto
        var weighting = LR_LOGRANK if w == 0 else (LR_WILCOXON if w == 1 else LR_PETO)
        var r = logrank(_p(dur), _p(all_ev), _p(wt), I32P(unsafe_from_address=Int(codes.unsafe_ptr())), n, 2, -1.0,
                        weighting, 0.0, 0.0)
        # the direct pass: one event per time, at risk n - j in all, group 0 holds ceil((n - j) / 2) of them
        var z = 0.0
        var v = 0.0
        var peto = 1.0
        for j in range(n):  # small-loop: the times
            var nn = Float64(n - j)
            var n0 = Float64((n - j + 1) // 2) if j % 2 == 0 else Float64((n - j) // 2)
            var d0 = 1.0 if j % 2 == 0 else 0.0
            var wj = 1.0
            if weighting == LR_WILCOXON:
                wj = nn
            elif weighting == LR_PETO:
                peto *= 1.0 - 1.0 / (nn + 1.0)
                wj = peto
            z += wj * (d0 - n0 / nn)
            if nn > 1.0:
                v += wj * wj * (nn - 1.0) / (nn - 1.0) / (nn * nn) * n0 * (nn - n0)
        var want = z * z / v
        require(abs(r.statistic - want) <= 1e-10 * want, "log-rank weighting " + String(w) + ": " + String(r.statistic)
                + " vs " + String(want))
    # (audit lane cxb-checks, 2026-12-11) read by the last logrank call through their addresses: named after it
    _ = dur^
    _ = all_ev^
    _ = wt^
    _ = codes^
    _ = none^


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
