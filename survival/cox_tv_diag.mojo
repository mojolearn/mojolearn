# SPDX-License-Identifier: Apache-2.0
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
survival exp(-H), times x subjects (lifelines' layout). One subject per host task item or device thread
(survival/cox_tv_device.mojo), the same body over binary64 words.

COST: the residuals and the test reuse ONE evaluation of the fit's step (the work of one Newton iteration) and one
pass over the event rows; host column only (a GPU library refuses them naming the CPU library). The path is O(rows
of the path x baseline times) per subject. No module state.
"""
from std.math import nan
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from survival.common import F64P, I32P, WP, mul, logd, expd, tasks_for, sort_ids, segments, chi2_sf
from survival.scan import I8P, flag_starts32
from survival.cox import (
    CoxData, HostCoxSteps, cox_prepare, cox_m, cox_width, COX_EFRON,
)
from survival.w64 import (
    WP64, IP32, W_ZERO, W_ONE, wadd, wsub, wmul, wdiv, wexp, wneg, wlt, wle, weq, wint, wp, ip,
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
    var count = Int(gcount[g])
    for k in range(p):  # the group's words
        abar[g * p + k] = W_ZERO
    if count == 0:
        return
    var last = Int(groups[g + 1]) - 1
    var row = rows + last * width
    var b = Int(bq[g]) if has_entry else -1
    var terms = count if ties == COX_EFRON else 1
    for l_term in range(terms):  # Efron's terms (one for Breslow), ascending
        var phi = wdiv(wint(l_term), wint(terms)) if ties == COX_EFRON else W_ZERO
        var r0 = row[0]
        if b >= 0:
            r0 = wsub(r0, erows[b * m])
        var d0 = wsub(r0, wmul(phi, row[m]))
        for k in range(p):  # covariates
            var r1 = row[1 + k]
            if b >= 0:
                r1 = wsub(r1, erows[b * m + 1 + k])
            var d1 = wsub(r1, wmul(phi, row[m + 1 + k]))
            abar[g * p + k] = wadd(abar[g * p + k], wdiv(d1, d0))
    for k in range(p):  # the average over the terms
        abar[g * p + k] = wdiv(abar[g * p + k], wint(terms))


@always_inline
def tv_path_body(s: Int, bounds: IP32, start: WP64, stop: WP64, x: WP64, strata: IP32, has_strata: Bool,
                 mean: WP64, params: WP64, p: Int, base_t: WP64, base_h: WP64, nb: Int, k: Int, times: WP64,
                 nt: Int, cum_dst: WP64, surv_dst: WP64, n_subjects: Int):
    """Subject s's cumulative hazard and survival along its path (module note) at the `nt` evaluation times
    (ascending), into column s of the times x subjects outputs. `bounds[s] .. bounds[s+1]` its rows (contiguous,
    ascending starts); `base_h` the baseline CUMULATIVE hazard (nb x k)."""
    var r0 = Int(bounds[s])
    var r1 = Int(bounds[s + 1])
    var h = W_ZERO
    var u = 0
    var r = r0
    # lane care-survival: the row's relative hazard exp((x_r - mean) . params) is formed once per path row, when the
    # walk first reaches it, and kept for every baseline time inside that row (it was re-formed, p products and one
    # exp, at each baseline time). Same fold, same words: same bits.
    var risk_row = -1
    var risk = W_ZERO
    for c in range(nt):  # the evaluation times, ascending
        var tc = times[c]
        while u < nb and wle(base_t[u], tc):  # the baseline event times up to this evaluation time
            var tu = base_t[u]
            while r < r1 and wlt(stop[r], tu):  # the path's rows ending before tu
                r += 1
            if r < r1 and wlt(start[r], tu):
                var st = Int(strata[r]) if has_strata else 0
                var prev = base_h[(u - 1) * k + st] if u > 0 else W_ZERO
                var dh = wsub(base_h[u * k + st], prev)
                if r != risk_row:
                    var eta = W_ZERO
                    for j in range(p):  # covariates, ascending (the fit's predict fold)
                        eta = wadd(eta, wmul(wsub(x[r * p + j], mean[j]), params[j]))
                    risk = wexp(eta)
                    risk_row = r
                h = wadd(h, wmul(dh, risk))
            u += 1
        cum_dst[c * n_subjects + s] = h
        surv_dst[c * n_subjects + s] = wexp(wneg(h))


# ================================================================ Schoenfeld residuals and the PH test (host)


struct Schoenfeld(Movable):
    """The event rows (caller row order), their times, their residuals (events x p, covariates' units) and the
    scaled residuals."""
    var count: Int
    var rows: List[Float64]          # the event rows' caller indices, as float64 words (the output's dtype)
    var times: List[Float64]
    var residuals: List[Float64]
    var scaled: List[Float64]

    def __init__(out self):
        self.count = 0
        self.rows = List[Float64]()
        self.times = List[Float64]()
        self.residuals = List[Float64]()
        self.scaled = List[Float64]()


def cox_schoenfeld_host(x: F64P, start: F64P, has_start: Bool, stop: F64P, event: F64P, weight: F64P,
                        strata: I32P, has_strata: Bool, n: Int, p: Int, k: Int, mean: List[Float64],
                        std: List[Float64], params: List[Float64], variance: List[Float64], ties: Int) raises -> Schoenfeld:
    """The fitted model's Schoenfeld residuals and scaled residuals (module note). `params` and `variance` in the
    covariates' units (params_, variance_matrix_); the step is evaluated at beta = params * std. The event rows are
    returned in time order (then row order), R's order."""
    var beta = List[Float64](length=max(p, 1), fill=0.0)
    for j in range(p):  # small-loop(p: the standardized coefficients)
        beta[j] = mul(params[j], std[j])
    var d = cox_prepare(x, stop, event, weight, strata, has_strata, start, has_start, n, p, k, mean.copy(), std.copy())
    var steps = HostCoxSteps(d^)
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
    for r in range(n):  # small-loop(n flags; one compare each)
        flags[r] = Int8(1) if steps.d.e[n - 1 - r] != 0.0 else Int8(0)
    var picked = flag_starts32(I8P(unsafe_from_address=Int(flags.unsafe_ptr())), n)
    var e_count = len(picked) - 1
    var out = Schoenfeld()
    out.count = e_count
    out.rows = List[Float64](length=max(e_count, 1), fill=0.0)
    out.times = List[Float64](length=max(e_count, 1), fill=0.0)
    out.residuals = List[Float64](length=max(e_count * p, 1), fill=0.0)
    out.scaled = List[Float64](length=max(e_count * p, 1), fill=0.0)
    var orp = F64P(unsafe_from_address=Int(out.rows.unsafe_ptr()))
    var otp = F64P(unsafe_from_address=Int(out.times.unsafe_ptr()))
    var oxp = F64P(unsafe_from_address=Int(out.residuals.unsafe_ptr()))
    var osp = F64P(unsafe_from_address=Int(out.scaled.unsafe_ptr()))
    var pkp = I32P(unsafe_from_address=Int(picked.unsafe_ptr()))
    var ordp = I32P(unsafe_from_address=Int(steps.d.order.unsafe_ptr()))
    var gop = I32P(unsafe_from_address=Int(steps.d.group_of.unsafe_ptr()))
    var xsp = F64P(unsafe_from_address=Int(steps.d.x.unsafe_ptr()))
    var tsp = F64P(unsafe_from_address=Int(steps.d.t.unsafe_ptr()))
    var abp = F64P(unsafe_from_address=Int(abar.unsafe_ptr()))
    var sdp = F64P(unsafe_from_address=Int(std.unsafe_ptr()))
    var vp = F64P(unsafe_from_address=Int(variance.unsafe_ptr()))
    var pp = F64P(unsafe_from_address=Int(params.unsafe_ptr()))
    var n_events = Float64(e_count)
    var units = tasks_for(e_count, e_count * p * p)
    var chunk = host_predict_chunk(e_count, units)

    def resid(unit: Int) {imm e_count, imm chunk, imm n, imm p, imm pkp, imm ordp, imm gop, imm xsp, imm tsp, imm abp,
                          imm sdp, imm vp, imm pp, imm orp, imm otp, imm oxp, imm osp, imm n_events}:
        for q in range(unit * chunk, min((unit + 1) * chunk, e_count)):  # this task's event rows
            var r = n - 1 - Int(pkp[q])  # its sorted position
            var g = Int(gop[r])
            orp[q] = Float64(Int(ordp[r]))
            otp[q] = tsp[r]
            for j in range(p):  # covariates: x_std - a, back to the covariates' units
                oxp[q * p + j] = mul(sdp[j], xsp[r * p + j] - abp[g * p + j])
            for j in range(p):  # the scaled residual n_events (V r) + params, the product ascending
                var s = 0.0
                for l in range(p):
                    s += mul(vp[j * p + l], oxp[q * p + l])
                osp[q * p + j] = mul(n_events, s) + pp[j]

    if e_count > 0:
        host_parallelize(resid, units)
    _ = len(abar)
    _ = len(flags)
    _ = len(picked)
    _ = steps^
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
    var rkp = F64P(unsafe_from_address=Int(ranks.unsafe_ptr()))
    var units = tasks_for(segs, n)
    var chunk = host_predict_chunk(segs, units)

    def place(unit: Int) {imm segs, imm chunk, imm idp, imm stp, imm rkp}:
        for s in range(unit * chunk, min((unit + 1) * chunk, segs)):  # this task's distinct values
            var avg = (Float64(stp[s] + 1) + Float64(stp[s + 1])) / 2.0
            for q in range(stp[s], stp[s + 1]):  # the tied positions
                rkp[idp[q]] = avg

    if segs > 0:
        host_parallelize(place, units)
    _ = len(ids)
    _ = len(starts)
    return ranks^


def _km_transform(start: F64P, has_start: Bool, stop: F64P, event: F64P, weight: F64P, n: Int,
                  times: List[Float64]) -> List[Float64]:
    """1 - S(t) at each event time t (ascending), S the weighted Kaplan-Meier estimate over the (start, stop] risk
    sets: S(t) = prod_{u <= t} (1 - d_u / Y_u), d_u the weighted events at u, Y_u the weighted rows with
    start < u <= stop. The at-risk weight of each distinct event time is one pass over the rows per time across the
    host cores; the product is a fold over the times in ascending order (serial by nature: a running product)."""
    var e = len(times)
    var uniq = List[Float64]()
    for q in range(e):  # small-loop(event times, ascending: the distinct ones)
        if q == 0 or times[q] != times[q - 1]:
            uniq.append(times[q])
    var nu = len(uniq)
    var d = List[Float64](length=max(nu, 1), fill=0.0)
    var y = List[Float64](length=max(nu, 1), fill=0.0)
    var up = F64P(unsafe_from_address=Int(uniq.unsafe_ptr()))
    var dp = F64P(unsafe_from_address=Int(d.unsafe_ptr()))
    var yp = F64P(unsafe_from_address=Int(y.unsafe_ptr()))
    var units = tasks_for(nu, nu * n)
    var chunk = host_predict_chunk(nu, units)

    def at_risk(unit: Int) {imm nu, imm chunk, imm up, imm dp, imm yp, imm start, imm has_start, imm stop,
                            imm event, imm weight, imm n}:
        for u in range(unit * chunk, min((unit + 1) * chunk, nu)):  # this task's distinct event times
            var t = up[u]
            var dsum = 0.0
            var ysum = 0.0
            for i in range(n):  # the rows, ascending (a fixed fold)
                var entered = (not has_start) or start[i] < t
                if entered and t <= stop[i]:
                    ysum += weight[i]
                    if stop[i] == t and event[i] != 0.0:
                        dsum += weight[i]
            dp[u] = dsum
            yp[u] = ysum

    if nu > 0:
        host_parallelize(at_risk, units)
    var surv = List[Float64](length=max(nu, 1), fill=1.0)
    var s = 1.0
    for u in range(nu):  # small-loop(distinct event times: the running product, serial by nature)
        if y[u] > 0.0:
            s = mul(s, 1.0 - d[u] / y[u])
        surv[u] = s
    var out = List[Float64](length=max(e, 1), fill=0.0)
    var u = 0
    for q in range(e):  # small-loop(event times: each takes its distinct time's value)
        while uniq[u] != times[q]:
            u += 1
        out[q] = 1.0 - surv[u]
    return out^


def cox_ph_test_host(sch: Schoenfeld, p: Int, se: List[Float64], transform: Int, start: F64P, has_start: Bool,
                     stop: F64P, event: F64P, weight: F64P, n: Int) raises -> List[Float64]:
    """The test statistic and p-value of every covariate (module note), 2p words: [T_0, p_0, T_1, p_1, ...]."""
    var e_count = sch.count
    if e_count < 2:
        raise Error("ValueError: proportional_hazard_test: at least two events are needed (" + String(e_count)
            + " observed)")
    var g = List[Float64](length=e_count, fill=0.0)
    if transform == COX_PH_IDENTITY:
        for q in range(e_count):  # small-loop(event rows: a copy)
            g[q] = sch.times[q]
    elif transform == COX_PH_LOG:
        for q in range(e_count):  # small-loop(event rows: one logarithm each)
            if not (sch.times[q] > 0.0):
                raise Error("ValueError: proportional_hazard_test: time_transform='log' needs positive event times")
            g[q] = logd(sch.times[q])
    elif transform == COX_PH_RANK:
        # the residuals' own times are read in place (lane care-survival: a serial copy of them was made first)
        g = _average_ranks(sch.times)
    elif transform == COX_PH_KM:
        g = _km_transform(start, has_start, stop, event, weight, n, sch.times)
    else:
        raise Error("ValueError: time_transform must be 'rank', 'km', 'identity' or 'log'")
    var gbar = 0.0
    for q in range(e_count):  # small-loop(event rows: a fixed ascending fold)
        gbar += g[q]
    gbar = gbar / Float64(e_count)
    var ss = 0.0
    for q in range(e_count):  # small-loop(event rows: a fixed ascending fold)
        ss += mul(g[q] - gbar, g[q] - gbar)
    var out = List[Float64](length=2 * p, fill=0.0)
    for j in range(p):  # small-loop(p: covariates; each a fixed fold over the event rows)
        var num = 0.0
        for q in range(e_count):
            num += mul(g[q] - gbar, sch.scaled[q * p + j])
        var t_stat = mul(num, num) / mul(mul(Float64(e_count), mul(se[j], se[j])), ss)
        out[2 * j] = t_stat
        out[2 * j + 1] = chi2_sf(t_stat, 1)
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
            if i == 0 or ids[i] != ids[i - 1]:
                fl[i] = Int8(1)
            elif start[i] < start[i - 1]:
                bd[0] = Int8(1)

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
            tv_path_body(s, bp_, sp, op, xp, stp, has_strata, mp, pp, p, btp, bhp, nb, k, tp, nt, cp, svp,
                         n_subjects)

    if n_subjects > 0:
        host_parallelize(subjects, units)
    _ = len(bounds)
