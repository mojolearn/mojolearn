# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The Aalen-Johansen estimator of the cumulative incidence of one cause among competing risks (lane nf-survx,
2026-12-01), as lifelines' `AalenJohansenFitter`.

THE TABLE. The survival family's Kaplan-Meier event table (survival/km.mojo `km_event_table`, called unchanged):
one row per unique time of the durations and entry times, with `at_risk`, `removed`, `entrance`, `censored` and
`observed` = the weight of the subjects with an event of ANY cause at that time. The same table is formed a second
time with the flags of the cause of interest (the keys, so the rows, are the same), which gives `observed_k`.

THE ESTIMATE. S is the all-cause Kaplan-Meier curve of survival/km.mojo `km_fit` on the table rows (lifelines'
rules for the population and for a row that empties the risk set). With the population n_u of row u (its at-risk
weight less its entrants, except on the first row: the rule `km_fit` uses), d_u its all-cause events and k_u its
events of the cause of interest,
    F(t_u) = sum over rows v <= u of S(t_{v-1}) k_v / n_v           (S(t_{-1}) = 1; a row with n_v <= 0 adds 0)
a prefix sum over the rows in the fixed order of survival/scan.mojo (survx/common.mojo `prefix_columns`).
TIES ARE EXACT. lifelines jitters event times that two causes share (its `jitter_level`, `seed`): here a row's
events of every cause are counted at their own time, which is the estimator's definition at a tie; nothing is drawn.

THE VARIANCE (the delta method of Marubini and Valsecchi, the form lifelines states):
    Var F(t) = sum_{v <= u} (F(t) - F(t_v))^2 d_v / (n_v (n_v - d_v))
             + sum_{v <= u} S(t_{v-1})^2 k_v (n_v - k_v) / n_v^3
             - 2 sum_{v <= u} (F(t) - F(t_v)) S(t_{v-1}) k_v / n_v^2
A first-sum term with n_v <= d_v is 0 (the curve is flat from there on, so its factor (F(t) - F(t_v)) is 0); a term
with n_v <= 0 is 0. The squares are expanded so every sum is a prefix over the rows (six columns, one blocked scan,
O(T) words, not lifelines' O(T^2) double sum):
    Var = F^2 A - 2 F B + C + D - 2 F E + 2 G,
    A = sum a, B = sum F a, C = sum F^2 a, D = sum b, E = sum c, G = sum F c  (a, b, c the three terms' factors).
PINNED: a variance word below 0 (the expansion's rounding near F(t_v) = F(t)) is written as 0.

THE BAND at level 1 - alpha, z the normal quantile of 1 - alpha / 2, se = sqrt(Var), on the log(-log) scale:
    lower = F ^ exp(-z se / (F log F)),  upper = F ^ exp(z se / (F log F))
(F log F < 0, so the lower exponent is above 1 and the upper below 1); where F is 0 or 1, or se is 0, the band is
[F, F]. Powers are exp(e log F) through the portable exp and log.

PARALLEL PLAN. The tables are the survival family's (parallel sort, per-row tasks, blocked scans); every table row
is one task unit of the term passes; the prefixes are survival/scan.mojo's fixed chunk tree; every output time is a
unit of the timeline read. No module state.
"""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from survival.common import F64P, mul, logd, expd, sqrtd, tasks_for, last_at_or_before, normal_quantile
from survival.km import KmFit, KmTable, km_fit, km_event_table, KM_CI_LOGLOG
from survx.common import indicator_eq, indicator_nonzero, prefix_columns

#: the event-table columns of `aj_table_rows` (time, removed, observed, observed_k, censored, entrance, at_risk)
comptime AJ_TABLE_COLUMNS = 7

#: the work columns of the variance pass (a, F a, F^2 a, b, c, F c)
comptime AJ_VAR_COLUMNS = 6


struct AjFit(Movable):
    """The fitted estimate: the event table, then the curve, its variance and band on the output timeline."""
    var table: KmTable
    var observed_k: List[Float64]
    var timeline: List[Float64]
    var cif: List[Float64]
    var variance: List[Float64]
    var lower: List[Float64]
    var upper: List[Float64]

    def __init__(out self):
        self.table = KmTable()
        self.observed_k = List[Float64]()
        self.timeline = List[Float64]()
        self.cif = List[Float64]()
        self.variance = List[Float64]()
        self.lower = List[Float64]()
        self.upper = List[Float64]()


@always_inline
def aj_population(s: Int, at_risk: F64P, entrance: F64P) -> Float64:
    """Row s's population: its at-risk weight less its entrants, except on the first row (survival/km.mojo
    `km_fit`, lifelines utils/__init__.py:873-881)."""
    return at_risk[s] - (entrance[s] if s > 0 else 0.0)


@always_inline
def aj_increment_body(s: Int, at_risk: F64P, entrance: F64P, obs_k: F64P, surv: F64P, dst: F64P):
    """Row s's term of the cumulative incidence: S(t_{s-1}) k_s / n_s (0 when n_s <= 0)."""
    var nn = aj_population(s, at_risk, entrance)
    var lag = surv[s - 1] if s > 0 else 1.0
    if nn > 0.0 and obs_k[s] != 0.0:
        dst[s] = mul(lag, obs_k[s] / nn)
    else:
        dst[s] = 0.0


@always_inline
def aj_var_terms_body(s: Int, at_risk: F64P, entrance: F64P, obs: F64P, obs_k: F64P, surv: F64P, cif: F64P,
                      dst: F64P):
    """Row s's six variance factors (module docstring THE VARIANCE): a, F a, F^2 a, b, c, F c."""
    var nn = aj_population(s, at_risk, entrance)
    var d = obs[s]
    var k = obs_k[s]
    var lag = surv[s - 1] if s > 0 else 1.0
    var f = cif[s]
    var a = 0.0
    var b = 0.0
    var c = 0.0
    if nn > 0.0:
        if nn > d and d != 0.0:
            a = d / mul(nn, nn - d)
        if k != 0.0:
            var n2 = mul(nn, nn)
            b = mul(mul(lag, lag), mul(k, nn - k)) / mul(n2, nn)
            c = mul(lag, k) / n2
    var row = s * AJ_VAR_COLUMNS
    dst[row] = a
    dst[row + 1] = mul(f, a)
    dst[row + 2] = mul(f, mul(f, a))
    dst[row + 3] = b
    dst[row + 4] = c
    dst[row + 5] = mul(f, c)


@always_inline
def aj_variance_at(f: Float64, sums: F64P, s: Int) -> Float64:
    """Var F(t_s) from the six prefix sums of row s (module docstring), the terms added left to right."""
    var row = s * AJ_VAR_COLUMNS
    var v = mul(f, mul(f, sums[row])) - mul(2.0, mul(f, sums[row + 1])) + sums[row + 2] + sums[row + 3]
    v = v - mul(2.0, mul(f, sums[row + 4])) + mul(2.0, sums[row + 5])
    if not (v > 0.0):
        return 0.0  # PINNED: rounding below 0 (or an exact 0) is 0
    return v


@always_inline
def aj_band(f: Float64, v: Float64, z: Float64) -> Tuple[Float64, Float64]:
    """The log(-log) band of F with variance v (module docstring THE BAND)."""
    if not (f > 0.0 and f < 1.0 and v > 0.0):
        return (f, f)
    var lf = logd(f)
    var r = mul(z, sqrtd(v)) / mul(f, lf)  # < 0
    var lower = expd(mul(expd(-r), lf))
    var upper = expd(mul(expd(r), lf))
    return (lower, upper)


def aj_fit(dur: F64P, codes: F64P, wt: F64P, entry: F64P, n: Int, has_entry: Bool, cause: Float64, timeline: F64P,
           n_timeline: Int, alpha: Float64) -> AjFit:
    """The Aalen-Johansen estimate of the cause `cause` from durations `dur`, event codes `codes` (0 censored, k the
    cause), weights `wt` and entry times (when `has_entry`); on the table times when `n_timeline` is 0, else on the
    caller's ascending `timeline`."""
    var fit = AjFit()
    var any_ev = indicator_nonzero(codes, n)
    var of_k = indicator_eq(codes, n, cause)
    var anyp = F64P(unsafe_from_address=Int(any_ev.unsafe_ptr()))
    var ofkp = F64P(unsafe_from_address=Int(of_k.unsafe_ptr()))
    var none = List[Float64](length=1, fill=0.0)
    var nonep = F64P(unsafe_from_address=Int(none.unsafe_ptr()))
    # the all-cause Kaplan-Meier on the table rows (n_timeline 0: the table's own times)
    var km = km_fit(dur, anyp, wt, entry, n, has_entry, nonep, 0, alpha, KM_CI_LOGLOG)
    var tk = km_event_table(dur, ofkp, wt, entry, n, has_entry)
    var t_count = km.table.count()
    fit.observed_k = tk.observed.copy()
    _ = tk^
    var atp = F64P(unsafe_from_address=Int(km.table.at_risk.unsafe_ptr()))
    var enp = F64P(unsafe_from_address=Int(km.table.entrance.unsafe_ptr()))
    var obp = F64P(unsafe_from_address=Int(km.table.observed.unsafe_ptr()))
    var okp = F64P(unsafe_from_address=Int(fit.observed_k.unsafe_ptr()))
    var svp = F64P(unsafe_from_address=Int(km.survival.unsafe_ptr()))
    # the cumulative incidence on the table rows: one term per row, then the fixed-order prefix
    var row_f = List[Float64](length=max(t_count, 1), fill=0.0)
    var rfp = F64P(unsafe_from_address=Int(row_f.unsafe_ptr()))
    var units = tasks_for(t_count, t_count * 4)
    var chunk = host_predict_chunk(t_count, units)

    def incs(unit: Int) {imm chunk, imm t_count, imm atp, imm enp, imm okp, imm svp, imm rfp}:
        for s in range(unit * chunk, min((unit + 1) * chunk, t_count)):  # this task's table rows
            aj_increment_body(s, atp, enp, okp, svp, rfp)

    host_parallelize(incs, units)
    prefix_columns(rfp, t_count, 1)
    # the variance's six prefix sums
    var work = List[Float64](length=max(t_count, 1) * AJ_VAR_COLUMNS, fill=0.0)
    var wkp = F64P(unsafe_from_address=Int(work.unsafe_ptr()))

    def var_terms(unit: Int) {imm chunk, imm t_count, imm atp, imm enp, imm obp, imm okp, imm svp, imm rfp, imm wkp}:
        for s in range(unit * chunk, min((unit + 1) * chunk, t_count)):  # this task's table rows
            aj_var_terms_body(s, atp, enp, obp, okp, svp, rfp, wkp)

    host_parallelize(var_terms, units)
    prefix_columns(wkp, t_count, AJ_VAR_COLUMNS)
    # the output timeline: the table's times, or the caller's read as a right-continuous step (0 before the first)
    var m = t_count if n_timeline == 0 else n_timeline
    fit.timeline = List[Float64](length=max(m, 1), fill=0.0)
    fit.cif = List[Float64](length=max(m, 1), fill=0.0)
    fit.variance = List[Float64](length=max(m, 1), fill=0.0)
    fit.lower = List[Float64](length=max(m, 1), fill=0.0)
    fit.upper = List[Float64](length=max(m, 1), fill=0.0)
    var ttp = F64P(unsafe_from_address=Int(km.table.times.unsafe_ptr()))
    var otp = F64P(unsafe_from_address=Int(fit.timeline.unsafe_ptr()))
    var ofp = F64P(unsafe_from_address=Int(fit.cif.unsafe_ptr()))
    var ovp = F64P(unsafe_from_address=Int(fit.variance.unsafe_ptr()))
    var olp = F64P(unsafe_from_address=Int(fit.lower.unsafe_ptr()))
    var oup = F64P(unsafe_from_address=Int(fit.upper.unsafe_ptr()))
    var given = n_timeline > 0
    var z = normal_quantile(1.0 - 0.5 * alpha)
    var o_units = tasks_for(m, m * 8)
    var o_chunk = host_predict_chunk(m, o_units)

    def read(unit: Int) {imm o_chunk, imm m, imm given, imm timeline, imm ttp, imm t_count, imm rfp, imm wkp, imm z,
                         imm otp, imm ofp, imm ovp, imm olp, imm oup}:
        for j in range(unit * o_chunk, min((unit + 1) * o_chunk, m)):  # this task's output times
            var t = timeline[j] if given else ttp[j]
            var at = j if not given else last_at_or_before(ttp, t_count, t)
            var f = 0.0
            var v = 0.0
            if at >= 0:
                f = rfp[at]
                v = aj_variance_at(f, wkp, at)
            otp[j] = t
            ofp[j] = f
            ovp[j] = v
            var band = aj_band(f, v, z)
            olp[j] = band[0]
            oup[j] = band[1]

    host_parallelize(read, o_units)
    # the table is copied, column by column (moving a field out of `km` would leave it partially destroyed:
    # AGENTS.md part 6)
    fit.table.times = km.table.times.copy()
    fit.table.removed = km.table.removed.copy()
    fit.table.observed = km.table.observed.copy()
    fit.table.censored = km.table.censored.copy()
    fit.table.entrance = km.table.entrance.copy()
    fit.table.at_risk = km.table.at_risk.copy()
    _ = len(any_ev)
    _ = len(of_k)
    _ = len(none)
    _ = len(row_f)
    _ = len(work)
    _ = len(km.survival)
    return fit^


def aj_table_rows(fit: AjFit) -> List[Float64]:
    """The event table as T x AJ_TABLE_COLUMNS rows: time, removed, observed (any cause), observed of the cause,
    censored, entrance, at risk; each row one task unit (a copy for the published `event_table_`)."""
    var t_count = fit.table.count()
    var out = List[Float64](length=max(t_count, 1) * AJ_TABLE_COLUMNS, fill=0.0)
    var op = F64P(unsafe_from_address=Int(out.unsafe_ptr()))
    var tp = F64P(unsafe_from_address=Int(fit.table.times.unsafe_ptr()))
    var rp = F64P(unsafe_from_address=Int(fit.table.removed.unsafe_ptr()))
    var bp = F64P(unsafe_from_address=Int(fit.table.observed.unsafe_ptr()))
    var kp = F64P(unsafe_from_address=Int(fit.observed_k.unsafe_ptr()))
    var cp = F64P(unsafe_from_address=Int(fit.table.censored.unsafe_ptr()))
    var ep = F64P(unsafe_from_address=Int(fit.table.entrance.unsafe_ptr()))
    var ap = F64P(unsafe_from_address=Int(fit.table.at_risk.unsafe_ptr()))
    var units = tasks_for(t_count, t_count * AJ_TABLE_COLUMNS)
    var chunk = host_predict_chunk(t_count, units)

    def copy_rows(unit: Int) {imm chunk, imm t_count, imm op, imm tp, imm rp, imm bp, imm kp, imm cp, imm ep, imm ap}:
        for s in range(unit * chunk, min((unit + 1) * chunk, t_count)):  # this task's rows
            var r = s * AJ_TABLE_COLUMNS
            op[r] = tp[s]
            op[r + 1] = rp[s]
            op[r + 2] = bp[s]
            op[r + 3] = kp[s]
            op[r + 4] = cp[s]
            op[r + 5] = ep[s]
            op[r + 6] = ap[s]

    host_parallelize(copy_rows, units)
    return out^


def aj_band_rows(fit: AjFit) -> List[Float64]:
    """The band as m x 2 rows (lower, upper) on the output timeline, each time one task unit."""
    var m = len(fit.timeline)
    var out = List[Float64](length=max(2 * m, 1), fill=0.0)
    var op = F64P(unsafe_from_address=Int(out.unsafe_ptr()))
    var lp = F64P(unsafe_from_address=Int(fit.lower.unsafe_ptr()))
    var up = F64P(unsafe_from_address=Int(fit.upper.unsafe_ptr()))
    var units = tasks_for(m, m)
    var chunk = host_predict_chunk(m, units)

    def copy_rows(unit: Int) {imm chunk, imm m, imm op, imm lp, imm up}:
        for j in range(unit * chunk, min((unit + 1) * chunk, m)):  # this task's times
            op[2 * j] = lp[j]
            op[2 * j + 1] = up[j]

    host_parallelize(copy_rows, units)
    return out^


def aj_read(times: F64P, cif: F64P, count: Int, xs: F64P, n_x: Int, dst: F64P):
    """The fitted cumulative incidence read at the times `xs` as a right-continuous step (0 before the first time),
    one output word per task unit."""
    var units = tasks_for(n_x, n_x * 8)
    var chunk = host_predict_chunk(n_x, units)

    def read(unit: Int) {imm chunk, imm n_x, imm times, imm cif, imm count, imm xs, imm dst}:
        for j in range(unit * chunk, min((unit + 1) * chunk, n_x)):  # this task's times
            var at = last_at_or_before(times, count, xs[j])
            dst[j] = cif[at] if at >= 0 else 0.0

    host_parallelize(read, units)
