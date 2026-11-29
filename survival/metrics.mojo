# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The survival metrics (lane survival-2, 2026-11-29), as lifelines 0.27 `utils.concordance_index` and
scikit-survival 0.22 `metrics`.

PAIRS. Subject i (an observed event) and subject j are COMPARABLE when t_j > t_i, or t_j == t_i and j is censored (a
subject censored at the time of an event outlived it): scikit-survival's `_get_comparable`. With r the predicted RISK
(higher means an earlier event) and `tol` the tie tolerance, a comparable pair is concordant when r_i > r_j + tol,
tied in risk when |r_i - r_j| <= tol, discordant otherwise. Harrell's C = (concordant + tied / 2) / comparable.
lifelines' score is a predicted SURVIVAL time (higher means later): its door passes r = -score and tol = 0 (exact
ties, lifelines'); scikit-survival's estimate is a risk with tied_tol (1e-8 by default).
Uno's C weights pair (i, j) by 1 / G(t_i)^2, G the Kaplan-Meier estimate of the CENSORING distribution of the training
data (events and censorings swapped), as a right-continuous step (G(t) includes a censoring at t), and keeps only the
test subjects with t < tau. The cumulative/dynamic AUC at time t: cases t_i <= t with an event, weight 1 / G(t_i);
controls t_j > t; AUC(t) = sum_cases w_i (controls below r_i + ties / 2) / sum_cases w_i |controls|.
Brier score at t: mean over test subjects of S_i(t)^2 [t_i <= t, event] / G(t_i) + (1 - S_i(t))^2 [t_i > t] / G(t)
(a zero G gives a zero term, scikit-survival's division by infinity); the integrated score is the trapezoid integral
over the times divided by their range.
Beyond the largest training time G keeps its last value.

COUNTS ARE EXACT. Every pair test is a compare; the per-subject counts are integers; the weighted sums are float64
folds in the fixed order of survival/scan.mojo (per subject over j ascending, then over subjects by chunks), so the
words do not depend on the core count. PARALLEL PLAN: one unit per block of subjects i (each walks every j), one unit
per (time, subject block) for the AUC, one unit per block of rows for the Brier terms.
"""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from survival.common import F64P, WP, mul, tasks_for, last_at_or_before
from survival.scan import fixed_column_sums
from survival.km import km_event_table

#: the words of `PairCounts.values`
comptime PC_NUMERATOR = 0
comptime PC_DENOMINATOR = 1
comptime PC_CONCORDANT = 2
comptime PC_DISCORDANT = 3
comptime PC_TIED_RISK = 4
comptime PC_TIED_TIME = 5
comptime PC_WORDS = 6


struct PairCounts(Movable):
    var values: List[Float64]

    def __init__(out self):
        self.values = List[Float64](length=PC_WORDS, fill=0.0)

    def cindex(self) -> Float64:
        var den = self.values[PC_DENOMINATOR]
        return self.values[PC_NUMERATOR] / den if den > 0.0 else 0.0


def pair_counts(t: F64P, e: F64P, risk: F64P, weight: F64P, has_weight: Bool, n: Int, tol: Float64) -> PairCounts:
    """The comparable, concordant, discordant and tied pairs (module docstring); `weight` (when given) weights each
    pair by its event subject i in the numerator and denominator; the integer counts count every pair."""
    var part = List[Float64](length=n * PC_WORDS, fill=0.0)
    var pp = F64P(unsafe_from_address=Int(part.unsafe_ptr()))
    var units = tasks_for(n, n * n)
    var chunk = host_predict_chunk(n, units)

    def rows(unit: Int) {imm t, imm e, imm risk, imm weight, imm has_weight, imm n, imm tol, imm pp, imm chunk}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's subjects
            if e[i] == 0.0:
                continue
            var wi = weight[i] if has_weight else 1.0  # a zero weight still counts its pairs (scikit-survival)
            var ti = t[i]
            var ri = risk[i]
            var conc = 0
            var disc = 0
            var tied = 0
            var same = 0
            for j in range(n):  # every other subject, ascending
                var tj = t[j]
                if not (tj > ti or (tj == ti and e[j] == 0.0)):
                    continue
                if tj == ti:
                    same += 1
                var d = ri - risk[j]
                if abs(d) <= tol:
                    tied += 1
                elif d > 0.0:
                    conc += 1
                else:
                    disc += 1
            var row = pp + i * PC_WORDS
            var comparable = conc + disc + tied
            row[PC_NUMERATOR] = mul(wi, Float64(conc)) + mul(0.5 * wi, Float64(tied))
            row[PC_DENOMINATOR] = mul(wi, Float64(comparable))
            row[PC_CONCORDANT] = Float64(conc)
            row[PC_DISCORDANT] = Float64(disc)
            row[PC_TIED_RISK] = Float64(tied)
            row[PC_TIED_TIME] = Float64(same)

    host_parallelize(rows, units)
    var out = PairCounts()
    fixed_column_sums(pp, n, PC_WORDS, F64P(unsafe_from_address=Int(out.values.unsafe_ptr())))
    _ = len(part)
    return out^


struct Censoring(Movable):
    """G, the Kaplan-Meier estimate of the censoring distribution of the training data, as a step function."""
    var times: List[Float64]
    var values: List[Float64]

    def __init__(out self):
        self.times = List[Float64]()
        self.values = List[Float64]()

    def at(self, x: Float64) -> Float64:
        var j = last_at_or_before(F64P(unsafe_from_address=Int(self.times.unsafe_ptr())), len(self.times), x)
        return 1.0 if j < 0 else self.values[j]


def censoring_estimate(t: F64P, e: F64P, n: Int) -> Censoring:
    """G(t) = prod over unique times u <= t of (1 - censored(u) / at_risk(u)), unweighted (scikit-survival's
    `CensoringDistributionEstimator`): the event table of survival/km.mojo, read with censorings as the events."""
    var ones = List[Float64](length=n, fill=1.0)
    var op = F64P(unsafe_from_address=Int(ones.unsafe_ptr()))
    var table = km_event_table(t, e, op, op, n, False)
    var out = Censoring()
    var running = 1.0
    for s in range(table.count()):  # serial by nature: the censoring curve's prefix product over unique times
        var r = table.at_risk[s]
        if r > 0.0:
            running = mul(running, 1.0 - table.censored[s] / r)
        out.times.append(table.times[s])
        out.values.append(running)
    _ = len(ones)
    return out^


def ipcw_weights(g: Censoring, t: F64P, e: F64P, n: Int, squared: Bool, tau: Float64, has_tau: Bool,
                 dst: F64P) raises:
    """dst[i] = 1 / G(t_i) (squared for Uno's C) for an event with t_i < tau, else 0; raises where G is zero."""
    var gt_n = len(g.times)
    var g_times = F64P(unsafe_from_address=Int(g.times.unsafe_ptr()))
    var g_values = F64P(unsafe_from_address=Int(g.values.unsafe_ptr()))
    var units = tasks_for(n, n * 8)
    var chunk = host_predict_chunk(n, units)
    var zero = List[Int](length=units, fill=0)
    var zp = WP(unsafe_from_address=Int(zero.unsafe_ptr()))

    def rows(unit: Int) {imm t, imm e, imm n, imm squared, imm tau, imm has_tau, imm dst, imm g_times, imm g_values,
                         imm gt_n, imm zp, imm chunk}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's subjects: a binary search each
            if e[i] == 0.0 or (has_tau and not (t[i] < tau)):
                dst[i] = 0.0
                continue
            var j = last_at_or_before(g_times, gt_n, t[i])
            var gv = 1.0 if j < 0 else g_values[j]
            if not (gv > 0.0):
                zp[unit] = 1
                dst[i] = 0.0
                continue
            dst[i] = 1.0 / mul(gv, gv) if squared else 1.0 / gv

    host_parallelize(rows, units)
    for u in range(units):  # small-loop(tasks: at most the core count)
        if zero[u] != 0:
            raise Error("ValueError: censoring survival function is zero at one or more time points")


def dynamic_auc(t: F64P, e: F64P, risk: F64P, risk_cols: Int, w: F64P, n: Int, times: F64P, n_times: Int,
                tol: Float64, dst: F64P):
    """AUC(times[k]) for every k (module docstring). `risk` is n x risk_cols (one column: the same risk at every
    time; else column k at times[k])."""
    var part = List[Float64](length=n_times * n * 2, fill=0.0)
    var pp = F64P(unsafe_from_address=Int(part.unsafe_ptr()))
    var total = n_times * n
    var units = tasks_for(total, total * n)
    var chunk = host_predict_chunk(total, units)

    def cells(unit: Int) {imm t, imm e, imm risk, imm risk_cols, imm w, imm n, imm times, imm tol, imm pp,
                          imm chunk, imm total}:
        for cell in range(unit * chunk, min((unit + 1) * chunk, total)):  # this task's (time, subject) cells
            var k = cell // n
            var i = cell % n
            var at = times[k]
            if e[i] == 0.0 or not (t[i] <= at) or w[i] == 0.0:
                continue
            var col = k if risk_cols > 1 else 0
            var ri = risk[i * risk_cols + col]
            var below = 0
            var tied = 0
            var controls = 0
            for j in range(n):  # the controls, ascending
                if not (t[j] > at):
                    continue
                controls += 1
                var d = ri - risk[j * risk_cols + col]
                if abs(d) <= tol:
                    tied += 1
                elif d > 0.0:
                    below += 1
            pp[(k * n + i) * 2] = mul(w[i], Float64(below)) + mul(0.5 * w[i], Float64(tied))
            pp[(k * n + i) * 2 + 1] = mul(w[i], Float64(controls))

    host_parallelize(cells, units)
    var sums = List[Float64](length=2, fill=0.0)
    for k in range(n_times):  # driver-loop: over the evaluation times (each sum a fixed-order fold of its cells)
        fixed_column_sums(pp + k * n * 2, n, 2, F64P(unsafe_from_address=Int(sums.unsafe_ptr())))
        dst[k] = sums[0] / sums[1] if sums[1] > 0.0 else 0.0
    _ = len(part)


def brier_terms(t: F64P, e: F64P, est: F64P, n: Int, times: F64P, n_times: Int, g: Censoring, dst: F64P):
    """The Brier score at every time (module docstring), each a fixed-order mean over the test subjects."""
    var gt = List[Float64](length=n_times, fill=0.0)
    for k in range(n_times):  # small-loop(evaluation times: G at each, a binary search)
        gt[k] = g.at(times[k])
    var gy = List[Float64](length=n, fill=0.0)
    var gyp = F64P(unsafe_from_address=Int(gy.unsafe_ptr()))
    var gtp = F64P(unsafe_from_address=Int(gt.unsafe_ptr()))
    var gt_n = len(g.times)
    var g_times = F64P(unsafe_from_address=Int(g.times.unsafe_ptr()))
    var g_values = F64P(unsafe_from_address=Int(g.values.unsafe_ptr()))
    var terms = List[Float64](length=n * n_times, fill=0.0)
    var tp = F64P(unsafe_from_address=Int(terms.unsafe_ptr()))
    var units = tasks_for(n, n * n_times)
    var chunk = host_predict_chunk(n, units)

    def rows(unit: Int) {imm t, imm e, imm est, imm n, imm times, imm n_times, imm gtp, imm gyp, imm g_times,
                         imm g_values, imm gt_n, imm tp, imm chunk}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's subjects
            var j = last_at_or_before(g_times, gt_n, t[i])
            gyp[i] = 1.0 if j < 0 else g_values[j]
            for k in range(n_times):  # the evaluation times
                var s = est[i * n_times + k]
                var v = 0.0
                if t[i] <= times[k]:
                    if e[i] != 0.0 and gyp[i] > 0.0:
                        v = mul(s, s) / gyp[i]
                elif gtp[k] > 0.0:
                    v = mul(1.0 - s, 1.0 - s) / gtp[k]
                tp[i * n_times + k] = v

    host_parallelize(rows, units)
    fixed_column_sums(tp, n, n_times, dst)
    for k in range(n_times):  # small-loop(evaluation times: the mean)
        dst[k] = dst[k] / Float64(n)
    _ = len(terms)
    _ = len(gy)
    _ = len(gt)


def trapezoid(y: F64P, x: F64P, count: Int) -> Float64:
    """NumPy's trapz(y, x), ascending terms."""
    var s = 0.0
    for k in range(1, count):  # small-loop(evaluation times)
        s += mul(x[k] - x[k - 1], 0.5 * (y[k] + y[k - 1]))
    return s
