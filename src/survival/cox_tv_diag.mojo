# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The time-varying Cox model's diagnostics and its prediction along a covariate path (lane NEW-BIOMED,
2026-12-06), for any fitted Cox model on (start, stop] rows (a plain fit is the case start = -inf: every row's
entry before every time).

SCHOENFELD RESIDUALS (`cox_schoenfeld_host`). For an event row i of tie group g (stratum s, time t), in the
covariates' units:
    r_i = x_i - xbar_g,    xbar_g = mean + std * a_g,
    a_g (standardized) = R1 / R0                                        (ties='breslow')
                       = (1/m) sum_{l=0}^{m-1} (R1 - (l/m) G1) / (R0 - (l/m) G0)     (ties='efron', m events)
with R. the risk sums of g's risk set (start < t <= stop, stratum s) and G. the sums over g's events: exactly the
words the fit's step forms (survival/cox.mojo `HostCoxSteps.evaluate` at the fitted beta: the scanned risk words,
less the late entrants', and the group's scanned event words), read at each group's last row. This is R's
residuals(coxph, type = "schoenfeld") (the Efron average for tied events); unweighted (R and lifelines multiply by
nothing for the schoenfeld kind; a weighted fit's residuals are its rows' own). SCALED (R's cox.zph, lifelines'
`scaled_schoenfeld`): s_i = n_events V r_i + params, V the fitted variance matrix.

THE PROPORTIONAL-HAZARDS TEST (`cox_ph_test_host`, lifelines.statistics.proportional_hazard_test's statistic per
covariate): with g_i a transform of the event times and gbar their mean,
    T_k = (sum_i (g_i - gbar) s_ik)^2 / (n_events se_k^2 sum_i (g_i - gbar)^2),   p_k = Q_chi2(T_k, 1).
Transforms: 'identity' (t), 'log' (log t), 'rank' (the average rank of t among the event times), 'km' (1 - S(t),
S the Kaplan-Meier estimate over the same (start, stop] risk sets, right-continuous at t). Every sum is a fixed
ascending fold over the event rows in time order.

PREDICTION ALONG A COVARIATE PATH (`tv_path_body`, R's survfit(coxph, newdata, id = ...)): a subject's path is its
(start, stop] rows with the covariates that hold on each; at a baseline event time u inside some row of the path
the cumulative hazard grows by dH0(u) exp((x(u) - mean) . params) (dH0 the baseline increment of the row's stratum),
outside the path by nothing. Read at the evaluation times (the baseline's by default) as cumulative hazard and
survival exp(-H), subjects x times, the shape the function states (lane w719, run r18: the words were written times x
subjects under that shape, so any call of other than one time or one subject read a scrambled matrix). One subject per host task item or device thread
(survival/cox_tv_device.mojo), the same body over binary64 words.

COST: the residuals and the test reuse ONE evaluation of the fit's step (the work of one Newton iteration) and one
pass over the event rows. Both columns (lane gpu-gaps, 2026-12-08): the GPU column runs the same bodies below on the
device (survival/cox_tv_diag_device.mojo over the shared device step, survival/survival_device.mojo
`DeviceCoxSteps`); it was refused on a GPU library before. The test's sums over the event rows (the transform's
sum, sum (g - gbar)^2 and each covariate's numerator) are survival/scan.mojo's fixed column sums and the
Kaplan-Meier transform's running product its segmented product scan, on both columns (bits change against the
serial folds above 256 event rows or 256 distinct event times; at or below that the tree is one chunk, the serial
fold's words). The path is O(rows of the path x baseline times) per subject. No module state.
"""
from std.math import nan
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from survival.common import F64P, I32P, WP, mul, logd, expd, tasks_for, sort_ids, segments
from core.tails64 import chi2_sf  # the one tail body (survival/common.mojo's alias removed)
from survival.scan import I8P, flag_starts32, fixed_column_sums, seg_scan_mul
from survival.cox import (
    CoxData, HostCoxSteps, cox_prepare, cox_m, cox_width, COX_EFRON,
)
from survival.w64 import (
    WP64, IP32, BP8, W_ZERO, W_ONE, W_TWO, wadd, wsub, wmul, wdiv, wexp, wlog, wneg, wlt, wle, weq, wint, wp, ip, bp,
    f2w, w2f,
)

comptime COX_PH_IDENTITY = 0
comptime COX_PH_LOG = 1
comptime COX_PH_RANK = 2
comptime COX_PH_KM = 3


@always_inline
def schoenfeld_group_body(g: Int, groups: IP32, gcount: IP32, rows: WP64, erows: WP64, bq: IP32, has_entry: Bool,
                          width: Int, m: Int, p: Int, ties: Int, abar: WP64):
    """Tie group g's standardized expected covariates a_g (module note) into abar[g * p ..]; zeros for a group with
    no event. `rows` the step's scanned work rows (risk words 0 .. m-1, event words m .. 2m-1), `erows` the scanned
    E-order risk words (m a row), `bq` each group's late-entrant bound (-1: none)."""
    var count = Int(gcount[unsafe_offset=g])
    for k in range(p):  # the group's words
        abar[unsafe_offset=g * p + k] = W_ZERO
    if count == 0:
        return
    var last = Int(groups[unsafe_offset=g + 1]) - 1
    var row = rows.unsafe_offset(last * width)
    var b = Int(bq[unsafe_offset=g]) if has_entry else -1
    var terms = count if ties == COX_EFRON else 1
    for l_term in range(terms):  # Efron's terms (one for Breslow), ascending
        var phi = wdiv(wint(l_term), wint(terms)) if ties == COX_EFRON else W_ZERO
        var r0 = row[unsafe_offset=0]
        if b >= 0:
            r0 = wsub(r0, erows[unsafe_offset=b * m])
        var d0 = wsub(r0, wmul(phi, row[unsafe_offset=m]))
        for k in range(p):  # covariates
            var r1 = row[unsafe_offset=1 + k]
            if b >= 0:
                r1 = wsub(r1, erows[unsafe_offset=b * m + 1 + k])
            var d1 = wsub(r1, wmul(phi, row[unsafe_offset=m + 1 + k]))
            abar[unsafe_offset=g * p + k] = wadd(abar[unsafe_offset=g * p + k], wdiv(d1, d0))
    for k in range(p):  # the average over the terms
        abar[unsafe_offset=g * p + k] = wdiv(abar[unsafe_offset=g * p + k], wint(terms))


@always_inline
def schoenfeld_flag_body(r: Int, n: Int, es: WP64, flags: BP8):
    """Position r of the reversed sorted order (time ascending): 1 when its row is an event."""
    flags[unsafe_offset=r] = Int8(1) if not weq(es[unsafe_offset=n - 1 - r], W_ZERO) else Int8(0)


@always_inline
def schoenfeld_resid_body(q: Int, n: Int, p: Int, picked: IP32, order: IP32, group_of: IP32, xs: WP64, ts: WP64,
                          abar: WP64, std: WP64, variance: WP64, params: WP64, n_events: UInt64, rows_dst: WP64,
                          times_dst: WP64, resid_dst: WP64, scaled_dst: WP64):
    """Event q (time ascending): its caller row, its time, its residual x_std - a_g back in the covariates' units,
    and its scaled residual n_events (V r) + params, the product ascending (module note)."""
    var r = n - 1 - Int(picked[unsafe_offset=q])  # its sorted position
    var g = Int(group_of[unsafe_offset=r])
    rows_dst[unsafe_offset=q] = wint(Int(order[unsafe_offset=r]))
    times_dst[unsafe_offset=q] = ts[unsafe_offset=r]
    for j in range(p):  # covariates: x_std - a, back to the covariates' units
        resid_dst[unsafe_offset=q * p + j] = wmul(std[unsafe_offset=j], wsub(xs[unsafe_offset=r * p + j], abar[unsafe_offset=g * p + j]))
    for j in range(p):  # the scaled residual, the product ascending
        var s = W_ZERO
        for l in range(p):
            s = wadd(s, wmul(variance[unsafe_offset=j * p + l], resid_dst[unsafe_offset=q * p + l]))
        scaled_dst[unsafe_offset=q * p + j] = wadd(wmul(n_events, s), params[unsafe_offset=j])


@always_inline
def ph_log_body(q: Int, times: WP64, g: WP64, bad: IP32):
    """The 'log' transform of event q's time; a time that is not positive sets the refusal flag."""
    var t = times[unsafe_offset=q]
    if wlt(W_ZERO, t):
        g[unsafe_offset=q] = wlog(t)
    else:
        g[unsafe_offset=q] = W_ZERO
        bad[unsafe_offset=0] = Int32(1)


@always_inline
def ph_rank_word(lo: Int, hi: Int) -> UInt64:
    """The average 1-based rank of the tied sorted positions [lo, hi)."""
    return wdiv(wadd(wint(lo + 1), wint(hi)), W_TWO)


# lane leftovers-a: ph_run_flag removed (the Kaplan-Meier transform's distinct times are the sorted event times'
# segments on both columns, `_km_transform`)


@always_inline
def km_at_risk_body(u: Int, uniq: WP64, start: WP64, has_start: Bool, stop: WP64, event: WP64, weight: WP64, n: Int,
                    d: WP64, y: WP64):
    """Distinct event time u's weighted events d_u and weighted rows at risk Y_u (start < u <= stop), the rows
    ascending (a fixed fold)."""
    var t = uniq[unsafe_offset=u]
    var dsum = W_ZERO
    var ysum = W_ZERO
    for i in range(n):  # the rows, ascending (a fixed fold)
        var entered = (not has_start) or wlt(start[unsafe_offset=i], t)
        if entered and wle(t, stop[unsafe_offset=i]):
            ysum = wadd(ysum, weight[unsafe_offset=i])
            if weq(stop[unsafe_offset=i], t) and not weq(event[unsafe_offset=i], W_ZERO):
                dsum = wadd(dsum, weight[unsafe_offset=i])
    d[unsafe_offset=u] = dsum
    y[unsafe_offset=u] = ysum


@always_inline
def km_factor_body(u: Int, d: WP64, y: WP64, f: WP64):
    """The Kaplan-Meier factor of distinct time u: 1 - d_u / Y_u, or 1 with no row at risk."""
    f[unsafe_offset=u] = wsub(W_ONE, wdiv(d[unsafe_offset=u], y[unsafe_offset=u])) if wlt(W_ZERO, y[unsafe_offset=u]) else W_ONE


@always_inline
def ph_terms_body(q: Int, g: WP64, gsum: UInt64, e_count: Int, scaled: WP64, p: Int, terms: WP64):
    """Event q's terms of the test's sums (p + 1 words a row): (g - gbar)^2, then (g - gbar) s_qj per covariate."""
    var gbar = wdiv(gsum, wint(e_count))
    var dg = wsub(g[unsafe_offset=q], gbar)
    var w = p + 1
    terms[unsafe_offset=q * w] = wmul(dg, dg)
    for j in range(p):  # covariates
        terms[unsafe_offset=q * w + 1 + j] = wmul(dg, scaled[unsafe_offset=q * p + j])


@always_inline
def ph_stat_word(num: UInt64, error: UInt64, e_count: UInt64, spread: UInt64) -> UInt64:
    """A covariate's statistic of the test (module note, T_k): `num` its numerator's sum, `error` its standard error, `spread`
    sum (g - gbar)^2. The one body of both columns."""
    return wdiv(wmul(num, num), wmul(wmul(e_count, wmul(error, error)), spread))


def ph_finish(sums: F64P, se: F64P, e_count: Int, p: Int) -> List[Float64]:
    """The statistic and p-value of every covariate from the test's p + 1 sums [sum (g - gbar)^2, numerators...]:
    2p words [T_0, p_0, T_1, p_1, ...] (a p-sized finish, one word pair per covariate)."""
    var ss = sums[unsafe_offset=0]
    var out = List[Float64](length=max(2 * p, 1), fill=0.0)
    for j in range(p):  # small-loop(p: covariates)
        var num = sums[unsafe_offset=1 + j]
        var t_stat = w2f(ph_stat_word(f2w(num), f2w(se[unsafe_offset=j]), wint(e_count), f2w(ss)))
        out[2 * j] = t_stat
        out[2 * j + 1] = chi2_sf(t_stat, 1)
    return out^


@always_inline
def tv_path_body(s: Int, bounds: IP32, start: WP64, stop: WP64, x: WP64, strata: IP32, has_strata: Bool,
                 mean: WP64, params: WP64, p: Int, base_t: WP64, base_h: WP64, nb: Int, k: Int, times: WP64,
                 nt: Int, cum_dst: WP64, surv_dst: WP64):
    """Subject s's cumulative hazard and survival along its path (module note) at the `nt` evaluation times
    (ascending), into row s of the subjects x times outputs. `bounds[s] .. bounds[s+1]` its rows (contiguous,
    ascending starts); `base_h` the baseline CUMULATIVE hazard (nb x k)."""
    var r0 = Int(bounds[unsafe_offset=s])
    var r1 = Int(bounds[unsafe_offset=s + 1])
    var h = W_ZERO
    var u = 0
    var r = r0
    # lane care-survival: the row's relative hazard exp((x_r - mean) . params) is formed once per path row, when the
    # walk first reaches it, and kept for every baseline time inside that row (it was re-formed, p products and one
    # exp, at each baseline time). Same fold, same words: same bits.
    var risk_row = -1
    var risk = W_ZERO
    for c in range(nt):  # the evaluation times, ascending
        var tc = times[unsafe_offset=c]
        while u < nb and wle(base_t[unsafe_offset=u], tc):  # the baseline event times up to this evaluation time
            var tu = base_t[unsafe_offset=u]
            while r < r1 and wlt(stop[unsafe_offset=r], tu):  # the path's rows ending before tu
                r += 1
            if r < r1 and wlt(start[unsafe_offset=r], tu):
                var st = Int(strata[unsafe_offset=r]) if has_strata else 0
                var prev = base_h[unsafe_offset=(u - 1) * k + st] if u > 0 else W_ZERO
                var dh = wsub(base_h[unsafe_offset=u * k + st], prev)
                if r != risk_row:
                    var eta = W_ZERO
                    for j in range(p):  # covariates, ascending (the fit's predict fold)
                        eta = wadd(eta, wmul(wsub(x[unsafe_offset=r * p + j], mean[unsafe_offset=j]), params[unsafe_offset=j]))
                    risk = wexp(eta)
                    risk_row = r
                h = wadd(h, wmul(dh, risk))
            u += 1
        cum_dst[unsafe_offset=s * nt + c] = h
        surv_dst[unsafe_offset=s * nt + c] = wexp(wneg(h))


# ================================================================ Schoenfeld residuals and the PH test (host)


struct Schoenfeld(Movable):
    """The event rows (caller row order), their times, their residuals (events x p, covariates' units) and the
    scaled residuals."""
    var count: Int
    var rows: List[Float64]          # the event rows' caller indices, as float64 words (the output's dtype)
    var times: List[Float64]
    var residuals: List[Float64]
    var scaled: List[Float64]
    # task T17: the flagged positions of the reversed sorted order (event q's sorted position is n - 1 - picked[q]),
    # then n: CoxPHFitter.compute_residuals places each event's row by them (survival/cox.mojo cox_sch_scatter_body)
    var picked: List[Int32]

    def __init__(out self):
        self.count = 0
        self.rows = List[Float64]()
        self.times = List[Float64]()
        self.residuals = List[Float64]()
        self.scaled = List[Float64]()
        self.picked = List[Int32]()


def cox_schoenfeld_host(x: F64P, start: F64P, has_start: Bool, stop: F64P, event: F64P, weight: F64P,
                        strata: I32P, has_strata: Bool, n: Int, p: Int, k: Int, mean: List[Float64],
                        std: List[Float64], params: List[Float64], variance: List[Float64], ties: Int) raises -> Schoenfeld:
    """The fitted model's Schoenfeld residuals and scaled residuals (module note). `params` and `variance` in the
    covariates' units (params_, variance_matrix_); the step is evaluated at beta = params * std. The event rows are
    returned in time order (then row order), R's order."""
    var d = cox_prepare(x, stop, event, weight, strata, has_strata, start, has_start, n, p, k, mean.copy(), std.copy())
    var steps = HostCoxSteps(d^)
    var out = cox_schoenfeld_on(steps, n, p, std, params, params, variance, ties, -1)
    _ = steps^
    return out^


def cox_schoenfeld_on(mut steps: HostCoxSteps, n: Int, p: Int, std: List[Float64], params: List[Float64],
                      shift: List[Float64], variance: List[Float64], ties: Int, scale_events: Int) raises -> Schoenfeld:
    """`cox_schoenfeld_host` over a prepared step (task T17: CoxPHFitter.compute_residuals prepares the fit's rows once
    and reads its lifelines order from the same words). `shift` is added to each scaled residual (R's cox.zph adds
    params; lifelines' scaled_schoenfeld adds nothing: zeros, x + 0 is x); `scale_events` is the event count the
    scaled residuals multiply by (lifelines' n_deaths, the fit's events), -1 for this data's own count."""
    var beta = List[Float64](length=max(p, 1), fill=0.0)
    for j in range(p):  # small-loop(p: the standardized coefficients)
        beta[j] = mul(params[j], std[j])
    _ = steps.evaluate(beta, ties)
    var m = cox_m(p)
    var width = cox_width(p)
    var g_count = steps.d.n_groups()
    var abar = List[Float64](length=max(g_count * p, 1), fill=0.0)
    var ap = wp(Int(abar.unsafe_ptr()))
    var grp = ip(Int(steps.d.groups.unsafe_ptr()))
    var gcp = ip(Int(steps.d.gcount.unsafe_ptr()))
    var rp = wp(Int(steps.rows.unsafe_ptr()))
    var erp = wp(Int(steps.erows.unsafe_ptr()))
    var bqp = ip(Int(steps.d.bq.unsafe_ptr()))
    var has_entry = steps.d.has_entry
    var g_units = tasks_for(g_count, g_count * m)
    var g_chunk = host_predict_chunk(g_count, g_units)

    def groups(unit: Int) {imm g_count, imm g_chunk, imm grp, imm gcp, imm rp, imm erp, imm bqp, imm has_entry,
                           imm width, imm m, imm p, imm ties, imm ap}:
        for g in range(unit * g_chunk, min((unit + 1) * g_chunk, g_count)):  # this task's tie groups
            schoenfeld_group_body(g, grp, gcp, rp, erp, bqp, has_entry, width, m, p, ties, ap)

    if g_count > 0:
        host_parallelize(groups, g_units)
    # the event rows in sorted order reversed (the sorted order is time descending): time ascending, R's order
    var flags = List[Int8](length=max(n, 1), fill=Int8(0))
    var flw = bp(Int(flags.unsafe_ptr()))
    var esw = wp(Int(steps.d.e.unsafe_ptr()))
    var f_units = tasks_for(n, n)
    var f_chunk = host_predict_chunk(n, f_units)

    # lane gpu-gaps: the flags across the cores with the device's body (was a serial loop over the n rows)
    def mark(unit: Int) {imm n, imm f_chunk, imm flw, imm esw}:
        for r in range(unit * f_chunk, min((unit + 1) * f_chunk, n)):  # this task's positions
            schoenfeld_flag_body(r, n, esw, flw)

    if n > 0:
        host_parallelize(mark, f_units)
    var picked = flag_starts32(I8P(unsafe_from_address=Int(flags.unsafe_ptr())), n)
    var e_count = len(picked) - 1
    var out = Schoenfeld()
    out.count = e_count
    out.rows = List[Float64](length=max(e_count, 1), fill=0.0)
    out.times = List[Float64](length=max(e_count, 1), fill=0.0)
    out.residuals = List[Float64](length=max(e_count * p, 1), fill=0.0)
    out.scaled = List[Float64](length=max(e_count * p, 1), fill=0.0)
    # lane gpu-gaps: the residuals are `schoenfeld_resid_body` over words, the device column's body (the same IEEE
    # operations as the float64 loop it replaces: same words)
    var orp = wp(Int(out.rows.unsafe_ptr()))
    var otp = wp(Int(out.times.unsafe_ptr()))
    var oxp = wp(Int(out.residuals.unsafe_ptr()))
    var osp = wp(Int(out.scaled.unsafe_ptr()))
    var pkp = ip(Int(picked.unsafe_ptr()))
    var ordp = ip(Int(steps.d.order.unsafe_ptr()))
    var gop = ip(Int(steps.d.group_of.unsafe_ptr()))
    var xsp = wp(Int(steps.d.x.unsafe_ptr()))
    var tsp = wp(Int(steps.d.t.unsafe_ptr()))
    var abp = wp(Int(abar.unsafe_ptr()))
    var sdp = wp(Int(std.unsafe_ptr()))
    var vp = wp(Int(variance.unsafe_ptr()))
    var pp = wp(Int(shift.unsafe_ptr()))
    var n_events = wint(e_count if scale_events < 0 else scale_events)
    var units = tasks_for(e_count, e_count * p * p)
    var chunk = host_predict_chunk(e_count, units)

    def resid(unit: Int) {imm e_count, imm chunk, imm n, imm p, imm pkp, imm ordp, imm gop, imm xsp, imm tsp, imm abp,
                          imm sdp, imm vp, imm pp, imm orp, imm otp, imm oxp, imm osp, imm n_events}:
        for q in range(unit * chunk, min((unit + 1) * chunk, e_count)):  # this task's event rows
            schoenfeld_resid_body(q, n, p, pkp, ordp, gop, xsp, tsp, abp, sdp, vp, pp, n_events, orp, otp, oxp, osp)

    if e_count > 0:
        host_parallelize(resid, units)
    _ = len(abar)
    _ = len(flags)
    swap(out.picked, picked)  # read by `resid` above through its address; kept by the result
    _ = len(shift)
    _ = len(variance)
    _ = len(std)
    return out^


def _average_ranks(values: List[Float64]) -> List[Float64]:
    """The average rank (1-based) of every value among `values` (ties share the mean of their ranks: SciPy's
    rankdata 'average')."""
    var n = len(values)
    var ids = sort_ids(F64P(unsafe_from_address=Int(values.unsafe_ptr())), n)
    var starts = segments(F64P(unsafe_from_address=Int(values.unsafe_ptr())), ids)
    var ranks = List[Float64](length=max(n, 1), fill=0.0)
    var segs = len(starts) - 1
    var idp = WP(unsafe_from_address=Int(ids.unsafe_ptr()))
    var stp = WP(unsafe_from_address=Int(starts.unsafe_ptr()))
    var rkp = wp(Int(ranks.unsafe_ptr()))
    var units = tasks_for(segs, n)
    var chunk = host_predict_chunk(segs, units)

    def place(unit: Int) {imm segs, imm chunk, imm idp, imm stp, imm rkp}:
        for s in range(unit * chunk, min((unit + 1) * chunk, segs)):  # this task's distinct values
            var avg = ph_rank_word(stp[unsafe_offset=s], stp[unsafe_offset=s + 1])  # the device column's word (same IEEE operations)
            for q in range(stp[unsafe_offset=s], stp[unsafe_offset=s + 1]):  # the tied positions
                rkp[unsafe_offset=idp[unsafe_offset=q]] = avg

    if segs > 0:
        host_parallelize(place, units)
    _ = len(ids)
    _ = len(starts)
    return ranks^


def _km_transform(start: F64P, has_start: Bool, stop: F64P, event: F64P, weight: F64P, n: Int,
                  times: List[Float64]) -> List[Float64]:
    """1 - S(t) at each event time t (ascending), S the weighted Kaplan-Meier estimate over the (start, stop] risk
    sets: S(t) = prod_{u <= t} (1 - d_u / Y_u), d_u the weighted events at u, Y_u the weighted rows with
    start < u <= stop. The distinct times are those of the event times SORTED ascending (lane leftovers-a, gpu-gaps'
    open doubt: lifelines fits one KaplanMeierFitter on every duration, strata ignored, and reads S at each event
    time; this took the runs of equal times in the residuals' order, strata descending then time ascending, so with
    strata the product ran over an unsorted sequence and a time present in two strata was a factor twice. Without
    strata the residuals' times are ascending and the words are unchanged). The at-risk weight of each distinct
    time is one pass over the rows per time across the host cores (`km_at_risk_body`); the running product is
    survival/scan.mojo's segmented product scan of the factors (lane gpu-gaps: the device column's scan; it was a
    serial fold, the same words up to 256 distinct times)."""
    var e = len(times)
    var tw = wp(Int(times.unsafe_ptr()))
    # the stable sort of the event times and their distinct values' segments (`_average_ranks`' helpers)
    var ids = sort_ids(F64P(unsafe_from_address=Int(times.unsafe_ptr())), e)
    var starts = segments(F64P(unsafe_from_address=Int(times.unsafe_ptr())), ids)
    var idp = WP(unsafe_from_address=Int(ids.unsafe_ptr()))
    var nu = len(starts) - 1
    var uniq = List[Float64](length=max(nu, 1), fill=0.0)
    var d = List[Float64](length=max(nu, 1), fill=0.0)
    var y = List[Float64](length=max(nu, 1), fill=0.0)
    var f = List[Float64](length=max(nu, 1), fill=1.0)
    var stp = WP(unsafe_from_address=Int(starts.unsafe_ptr()))
    var uw = wp(Int(uniq.unsafe_ptr()))
    var dw_ = wp(Int(d.unsafe_ptr()))
    var yw = wp(Int(y.unsafe_ptr()))
    var fw = wp(Int(f.unsafe_ptr()))
    var sw = wp(Int(start))
    var ow = wp(Int(stop))
    var evw = wp(Int(event))
    var ww = wp(Int(weight))
    var units = tasks_for(nu, nu * n)
    var chunk = host_predict_chunk(nu, units)

    def at_risk(unit: Int) {imm nu, imm chunk, imm tw, imm idp, imm stp, imm uw, imm dw_, imm yw, imm fw, imm sw,
                            imm has_start, imm ow, imm evw, imm ww, imm n}:
        for u in range(unit * chunk, min((unit + 1) * chunk, nu)):  # this task's distinct event times
            uw[unsafe_offset=u] = tw[unsafe_offset=idp[unsafe_offset=stp[unsafe_offset=u]]]
            km_at_risk_body(u, uw, sw, has_start, ow, evw, ww, n, dw_, yw)
            km_factor_body(u, dw_, yw, fw)

    if nu > 0:
        host_parallelize(at_risk, units)
        var first = List[Int8](length=nu, fill=Int8(0))
        first[0] = Int8(1)
        seg_scan_mul(F64P(unsafe_from_address=Int(f.unsafe_ptr())), nu, 1, 0, 1,
                     I8P(unsafe_from_address=Int(first.unsafe_ptr())))
        _ = len(first)
    var out = List[Float64](length=max(e, 1), fill=0.0)
    var outw = wp(Int(out.unsafe_ptr()))
    var o_units = tasks_for(nu, e)
    var o_chunk = host_predict_chunk(nu, o_units)

    def place(unit: Int) {imm nu, imm o_chunk, imm idp, imm stp, imm fw, imm outw}:
        for u in range(unit * o_chunk, min((unit + 1) * o_chunk, nu)):  # this task's distinct times
            var v = wsub(W_ONE, fw[unsafe_offset=u])
            for q in range(stp[unsafe_offset=u], stp[unsafe_offset=u + 1]):  # the time's sorted positions: each event row of that time
                outw[unsafe_offset=idp[unsafe_offset=q]] = v

    if nu > 0:
        host_parallelize(place, o_units)
    _ = len(ids)
    _ = len(starts)
    _ = len(uniq)
    _ = len(d)
    _ = len(y)
    _ = len(f)
    return out^


def cox_ph_test_host(sch: Schoenfeld, p: Int, se: List[Float64], transform: Int, start: F64P, has_start: Bool,
                     stop: F64P, event: F64P, weight: F64P, n: Int) raises -> List[Float64]:
    """The test statistic and p-value of every covariate (module note), 2p words: [T_0, p_0, T_1, p_1, ...]."""
    var e_count = sch.count
    if e_count < 2:
        raise Error("ValueError: proportional_hazard_test: at least two events are needed (" + String(e_count)
            + " observed)")
    var g = List[Float64](length=e_count, fill=0.0)
    var tw = wp(Int(sch.times.unsafe_ptr()))
    var gw = wp(Int(g.unsafe_ptr()))
    var units = tasks_for(e_count, e_count * (p + 1))
    var chunk = host_predict_chunk(e_count, units)
    var bad = List[Int32](length=1, fill=Int32(0))
    var bw = ip(Int(bad.unsafe_ptr()))

    def logs(unit: Int) {imm e_count, imm chunk, imm tw, imm gw, imm bw}:
        for q in range(unit * chunk, min((unit + 1) * chunk, e_count)):  # this task's event rows
            ph_log_body(q, tw, gw, bw)

    if transform == COX_PH_IDENTITY:
        for q in range(e_count):  # small-loop(event rows: a copy)
            g[q] = sch.times[q]
    elif transform == COX_PH_LOG:
        host_parallelize(logs, units)
        if bad[0] != 0:
            raise Error("ValueError: proportional_hazard_test: time_transform='log' needs positive event times")
    elif transform == COX_PH_RANK:
        # the residuals' own times are read in place (lane care-survival: a serial copy of them was made first)
        g = _average_ranks(sch.times)
    elif transform == COX_PH_KM:
        g = _km_transform(start, has_start, stop, event, weight, n, sch.times)
    else:
        raise Error("ValueError: time_transform must be 'rank', 'km', 'identity' or 'log'")
    # lane gpu-gaps: the sums are survival/scan.mojo's fixed column sums of the device column's terms (was three
    # serial folds over the event rows, the same words up to 256 events)
    var gsum = List[Float64](length=1, fill=0.0)
    fixed_column_sums(F64P(unsafe_from_address=Int(g.unsafe_ptr())), e_count, 1,
                      F64P(unsafe_from_address=Int(gsum.unsafe_ptr())))
    var gs = wp(Int(gsum.unsafe_ptr()))[unsafe_offset=0]
    _ = len(gsum)
    var terms = List[Float64](length=e_count * (p + 1), fill=0.0)
    var trw = wp(Int(terms.unsafe_ptr()))
    var scw = wp(Int(sch.scaled.unsafe_ptr()))
    var gt = wp(Int(g.unsafe_ptr()))  # the transform's words (a rank or km transform replaced the list)

    def term_rows(unit: Int) {imm e_count, imm chunk, imm gt, imm gs, imm scw, imm p, imm trw}:
        for q in range(unit * chunk, min((unit + 1) * chunk, e_count)):  # this task's event rows
            ph_terms_body(q, gt, gs, e_count, scw, p, trw)

    host_parallelize(term_rows, units)
    var sums = List[Float64](length=p + 1, fill=0.0)
    fixed_column_sums(F64P(unsafe_from_address=Int(terms.unsafe_ptr())), e_count, p + 1,
                      F64P(unsafe_from_address=Int(sums.unsafe_ptr())))
    var out = ph_finish(F64P(unsafe_from_address=Int(sums.unsafe_ptr())),
                        F64P(unsafe_from_address=Int(se.unsafe_ptr())), e_count, p)
    _ = len(g)
    _ = len(terms)
    _ = len(sums)
    _ = len(bad)
    return out^


# ================================================================ the path (host column)


def tv_path_bounds(ids: F64P, start: F64P, n: Int) raises -> List[Int32]:
    """The subjects of a path table: rows of one id contiguous, starts ascending within it (refused in words
    otherwise); returns each subject's first row, then n."""
    var flags = List[Int8](length=max(n, 1), fill=Int8(0))
    var bad = List[Int8](length=1, fill=Int8(0))
    var fl = I8P(unsafe_from_address=Int(flags.unsafe_ptr()))
    var bd = I8P(unsafe_from_address=Int(bad.unsafe_ptr()))
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)

    def mark(unit: Int) {imm n, imm chunk, imm fl, imm bd, imm ids, imm start}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            if i == 0 or ids[unsafe_offset=i] != ids[unsafe_offset=i - 1]:
                fl[unsafe_offset=i] = Int8(1)
            elif start[unsafe_offset=i] < start[unsafe_offset=i - 1]:
                bd[unsafe_offset=0] = Int8(1)

    if n > 0:
        host_parallelize(mark, units)
    if bad[0] != 0:
        raise Error("ValueError: the path's rows of each subject must be contiguous with ascending start times")
    var b = flag_starts32(fl, n)
    _ = len(flags)
    _ = len(bad)
    return b^


def tv_path_host(bounds: List[Int32], start: F64P, stop: F64P, x: F64P, strata: I32P, has_strata: Bool,
                 mean: F64P, params: F64P, p: Int, base_t: F64P, base_h: F64P, nb: Int, k: Int, times: F64P,
                 nt: Int, cum_dst: F64P, surv_dst: F64P):
    """`tv_path_body` for every subject across the host cores."""
    var n_subjects = len(bounds) - 1
    var bp_ = ip(Int(bounds.unsafe_ptr()))
    var sp = wp(Int(start))
    var op = wp(Int(stop))
    var xp = wp(Int(x))
    var stp = ip(Int(strata))
    var mp = wp(Int(mean))
    var pp = wp(Int(params))
    var btp = wp(Int(base_t))
    var bhp = wp(Int(base_h))
    var tp = wp(Int(times))
    var cp = wp(Int(cum_dst))
    var svp = wp(Int(surv_dst))
    var units = tasks_for(n_subjects, n_subjects * (nb + nt))
    var chunk = host_predict_chunk(n_subjects, units)

    def subjects(unit: Int) {imm n_subjects, imm chunk, imm bp_, imm sp, imm op, imm xp, imm stp, imm has_strata,
                             imm mp, imm pp, imm p, imm btp, imm bhp, imm nb, imm k, imm tp, imm nt, imm cp, imm svp}:
        for s in range(unit * chunk, min((unit + 1) * chunk, n_subjects)):  # this task's subjects
            tv_path_body(s, bp_, sp, op, xp, stp, has_strata, mp, pp, p, btp, bhp, nb, k, tp, nt, cp, svp)

    if n_subjects > 0:
        host_parallelize(subjects, units)
    _ = len(bounds)
