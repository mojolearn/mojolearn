# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""CoxPHFitter WITH A PARAMETRIC BASELINE (lane w988, 2026-12-28): baseline_estimation_method 'spline' and 'piecewise',
lifelines' two fully parametric proportional hazards models, fitted by maximum likelihood on (entry, duration].

THE MODELS (lifelines 0.30.3 fitters/coxph_fitter.py ParametricSplinePHFitter, ParametricPiecewiseBaselinePHFitter).
eta = x . beta + phi_0; phi_0 is the ONE constant of every stratum (lifelines' Intercept), and each stratum has its own
phi_1 .. phi_{K-1}: P = p + 1 + (K - 1) strata parameters, in that order (`cb_slot`).
  spline     (Royston and Parmar, Statistics in Medicine 21, 2002): with u = log t and the knots k_1 < .. < k_K in u,
             log H(t | x) = eta + phi_1 u + sum over i = 2 .. K-1 of phi_i v_i(u),
             v_i(u) = (u - k_i)+^3 - l_i (u - k_1)+^3 - (1 - l_i) (u - k_K)+^3, l_i = (k_K - k_i) / (k_K - k_1),
             linear in u outside the knots. K = 2 is the Weibull model. The knots are the logarithms of the caller's K
             times, or of K = n_baseline_knots + 1 percentiles, evenly from the 5th to the 95th, of the event times (of
             every duration where there are at most four events; linear in time between two of them, as numpy's).
             lifelines has one more parameter for K given knots, whose v is 0 at every time; it is left out here.
  piecewise  breakpoints b_1 < .. < b_{K-1}: the hazard is exp(eta) on (0, b_1] and exp(eta + phi_j) on
             (b_j, b_{j+1}], b_K infinite.
The published phi_0 is at x = 0. The published tables are at the covariates' medians (of each stratum's rows), lifelines'
`_central_values`.

THE LOG-LIKELIHOOD of a row of weight w: w (event * log h(t | x) - H(t | x) + H(entry | x)); the penalty is the weights'
total times penalizer * ((1 - l1) b^2 / 2 + l1 softabs(b)) on every parameter but phi_0 (lifelines `_add_penalty`,
`_find_cols_to_not_penalize`), the slopes standardized, softabs as survival/cox.mojo with the sharpness 8, 32, 128, 512,
2048 in turn, each fitted from the one before (one fit when l1 is 0). The null model has the same penalty on its own
phi_1 .. phi_{K-1}, so it is nested in the model (lifelines' null fit also penalizes phi_0, its only column there).

THE FIT. The covariates standardized (the Cox fit's moments); Newton with the exact gradient and Hessian; the direction
solves (-H + mu I) d = g, mu the smallest of 0, 1e-8 m, 1e-7 m, .. (twenty tries, m the largest diagonal) that has a
Cholesky factor; the step t = 1, 1/2, .. (31 tries) is the first whose log-likelihood is finite and not lower (a spline
whose log H falls at an event has none); converged when the step or the Newton decrement is below `precision` or the
relative change below `r_precision`. The start: beta 0 and the constant hazard events / time at risk of all rows,
fitted once without covariates (the null model, whose log-likelihood is log_likelihood_null_), then with them.

ONE BODY PER STEP, TWO COLUMNS: the bodies below run per row block on the host cores (`HostBaseline`) and one row a
thread on the device (survival/cox_baseline_device.mojo `DeviceBaseline`); the sums are survival/scan.mojo's fixed tree.
The Newton driver and its P x P solve are the host step of an iteration in both, as survival/cox.mojo `cox_newton`'s.
No module state.
"""
from std.memory import unsafe_memcpy
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from cholesky.chol_cell import chol_factor64, chol_solve64, chol_inverse64
from survival.common import F64P, I32P, mul, logd, sqrtd, tasks_for, sort_ids, segments
from survival.scan import fixed_column_sums
from survival.w64 import (
    WP64, IP32, W_ZERO, W_ONE, W_INF, wadd, wsub, wmul, wdiv, wneg, wexp, wlog, wlt, wle, wgt, weq, wint, wp, ip,
    words_of, ids_of, floats_of, places_of,
)
from survival.cox import (
    CoxStep, column_moments, cox_step_from_sums, cox_penalize, narrow_ids, stable_by_code, tri_count, tri_index,
)
from survival.run import (
    CoxFitRequest, WordReader, Words, _host_sandwich, fp, COX_OUT_LOGLIK, COX_OUT_LL_NULL, COX_OUT_CINDEX,
    COX_OUT_EVENTS, COX_OUT_ITERATIONS, COX_OUT_CONVERGED, COX_OUT_TIMES, check_moments,
)
from survival.metrics import PairCounts, pair_counts, PC_WORDS

comptime COX_BASELINE_BRESLOW = 0
comptime COX_BASELINE_SPLINE = 1
comptime COX_BASELINE_PIECEWISE = 2

#: the requests of this module (survival/run.mojo's RUN_* go on to 11): a fit, and a fitted model's curves
comptime RUN_COX_BASELINE_FIT = 12
comptime RUN_COX_BASELINE_CURVE = 13

comptime _THREE = UInt64(0x4008000000000000)


# ================================================================ the bodies (host and device columns)


@always_inline
def cb_time_width(k: Int) -> Int:
    """Words of a row's time part: three blocks of K and log t. Spline: the basis at the duration, its slope in log t,
    the basis at the entry (its first word 0 without an entry above 0). Piecewise: the time at risk in each interval,
    the interval of the duration as 0 and 1, the last block unused."""
    return 3 * k + 1


@always_inline
def cb_slot(p: Int, s: Int, j: Int, k: Int) -> Int:
    """The place among the parameters of stratum s's phi_j: phi_0 is every stratum's."""
    return p if j == 0 else p + s * (k - 1) + j


@always_inline
def cb_parameters(p: Int, strata: Int, k: Int) -> Int:
    """The parameters of a fit: the slopes, the constant, and K - 1 of each stratum."""
    return p + 1 + strata * (k - 1)


@always_inline
def cb_basis_body(j: Int, u: UInt64, knots: WP64, k: Int, mut value: UInt64, mut slope: UInt64):
    """The spline's basis function j at u and its slope (module docstring)."""
    if j == 0:
        value = W_ONE
        slope = W_ZERO
        return
    if j == 1:
        value = u
        slope = W_ONE
        return
    var first = knots[unsafe_offset=0]
    var last = knots[unsafe_offset=k - 1]
    var at = knots[unsafe_offset=j - 1]
    var share = wdiv(wsub(last, at), wsub(last, first))
    value = W_ZERO
    slope = W_ZERO
    if wgt(u, at):
        var a = wsub(u, at)
        slope = wmul(a, a)
        value = wmul(slope, a)
    if wgt(u, first):
        var a = wsub(u, first)
        var square = wmul(a, a)
        slope = wsub(slope, wmul(share, square))
        value = wsub(value, wmul(share, wmul(square, a)))
    if wgt(u, last):
        var a = wsub(u, last)
        var square = wmul(a, a)
        var rest = wsub(W_ONE, share)
        slope = wsub(slope, wmul(rest, square))
        value = wsub(value, wmul(rest, wmul(square, a)))
    slope = wmul(_THREE, slope)


@always_inline
def cb_within_body(j: Int, t: UInt64, breaks: WP64, k: Int) -> UInt64:
    """The part of (0, t] in interval j of the K intervals between the breakpoints."""
    var lo = breaks[unsafe_offset=j - 1] if j > 0 else W_ZERO
    if not wgt(t, lo):
        return W_ZERO
    if j < k - 1 and wgt(t, breaks[unsafe_offset=j]):
        return wsub(breaks[unsafe_offset=j], lo)
    return wsub(t, lo)


@always_inline
def cb_interval_body(t: UInt64, breaks: WP64, k: Int) -> Int:
    """The interval (b_j, b_{j+1}] of t."""
    var j = 0
    while j < k - 1 and wgt(t, breaks[unsafe_offset=j]):  # small-loop(the breakpoints)
        j += 1
    return j


@always_inline
def cb_time_body[model: Int](i: Int, t: WP64, entry: WP64, has_entry: Bool, knots: WP64, k: Int, dst: WP64):
    """Row i's time part (`cb_time_width`), the same at every parameter."""
    var row = dst.unsafe_offset(i * cb_time_width(k))
    var ti = t[unsafe_offset=i]
    var from_ = entry[unsafe_offset=i] if has_entry else W_ZERO
    var late = wgt(from_, W_ZERO)
    var u = wlog(ti)
    row[unsafe_offset=3 * k] = u
    comptime if model == COX_BASELINE_PIECEWISE:
        var at = cb_interval_body(ti, knots, k)
        for j in range(k):  # small-loop(the baseline's parameters)
            var span = cb_within_body(j, ti, knots, k)
            if late:
                span = wsub(span, cb_within_body(j, from_, knots, k))
            row[unsafe_offset=j] = span
            row[unsafe_offset=k + j] = W_ONE if j == at else W_ZERO
            row[unsafe_offset=2 * k + j] = W_ZERO
        return
    var v = W_ZERO if not late else wlog(from_)
    for j in range(k):  # small-loop(the baseline's parameters)
        var value = W_ZERO
        var slope = W_ZERO
        cb_basis_body(j, u, knots, k, value, slope)
        row[unsafe_offset=j] = value
        row[unsafe_offset=k + j] = slope
        value = W_ZERO
        if late:
            cb_basis_body(j, v, knots, k, value, slope)
        row[unsafe_offset=2 * k + j] = value


@always_inline
def cb_row_body[model: Int](i: Int, z: WP64, p: Int, time: WP64, k: Int, codes: IP32, has_strata: Bool, e: WP64,
                w: WP64, b: WP64, big_p: Int, width: Int, dst: WP64):
    """Row i's weighted log-likelihood, gradient and packed Hessian (width 1 + P + P(P + 1) / 2) at the parameters b:
    the p standardized slopes, then the baseline's (`cb_slot`). p is 0 for the null model (z is not read)."""
    var row = dst.unsafe_offset(i * width)
    for q in range(width):  # the row's words: another stratum's stay 0
        row[unsafe_offset=q] = W_ZERO
    var tb = time.unsafe_offset(i * cb_time_width(k))
    var s = Int(codes[unsafe_offset=i]) if has_strata else 0
    var wi = w[unsafe_offset=i]
    var ev = not weq(e[unsafe_offset=i], W_ZERO)
    var eta = W_ZERO
    for j in range(p):  # covariates, ascending
        eta = wadd(eta, wmul(z[unsafe_offset=i * p + j], b[unsafe_offset=j]))
    var base = 1 + big_p
    comptime if model == COX_BASELINE_PIECEWISE:
        eta = wadd(eta, b[unsafe_offset=p])
        var total = W_ZERO
        var ll = W_ZERO
        for j in range(k):  # small-loop(the intervals, ascending)
            var at = cb_slot(p, s, j, k)
            var rate = eta if j == 0 else wadd(eta, b[unsafe_offset=at])
            var hj = W_ZERO
            if not weq(tb[unsafe_offset=j], W_ZERO):
                hj = wmul(wexp(rate), tb[unsafe_offset=j])
            total = wadd(total, hj)
            var g = wneg(hj)
            if ev and not weq(tb[unsafe_offset=k + j], W_ZERO):
                g = wadd(g, W_ONE)
                ll = rate
            if j == 0:
                continue  # the constant is in every interval: its words follow the loop
            row[unsafe_offset=1 + at] = wmul(wi, g)
            var curve = wneg(wmul(wi, hj))
            row[unsafe_offset=base + tri_index(big_p, at, at)] = curve
            row[unsafe_offset=base + tri_index(big_p, p, at)] = curve
            for a in range(p):  # covariates, ascending
                row[unsafe_offset=base + tri_index(big_p, a, at)] = wneg(
                    wmul(wi, wmul(hj, z[unsafe_offset=i * p + a])))
        row[unsafe_offset=0] = wmul(wi, wsub(ll, total))
        var left = wsub(W_ONE if ev else W_ZERO, total)
        row[unsafe_offset=1 + p] = wmul(wi, left)
        row[unsafe_offset=base + tri_index(big_p, p, p)] = wneg(wmul(wi, total))
        for a in range(p):  # covariates, ascending
            var za = z[unsafe_offset=i * p + a]
            row[unsafe_offset=1 + a] = wmul(wi, wmul(left, za))
            row[unsafe_offset=base + tri_index(big_p, a, p)] = wneg(wmul(wi, wmul(total, za)))
            for c in range(a, p):
                row[unsafe_offset=base + tri_index(big_p, a, c)] = wneg(
                    wmul(wi, wmul(total, wmul(za, z[unsafe_offset=i * p + c]))))
        return
    var level = eta
    var slope = W_ZERO
    for j in range(k):  # small-loop(the baseline's parameters, ascending)
        var phi = b[unsafe_offset=cb_slot(p, s, j, k)]
        level = wadd(level, wmul(phi, tb[unsafe_offset=j]))
        slope = wadd(slope, wmul(phi, tb[unsafe_offset=k + j]))
    var h = wexp(level)
    var he = W_ZERO
    if not weq(tb[unsafe_offset=2 * k], W_ZERO):
        var before = eta
        for j in range(k):  # small-loop(the baseline's parameters, ascending)
            before = wadd(before, wmul(b[unsafe_offset=cb_slot(p, s, j, k)], tb[unsafe_offset=2 * k + j]))
        he = wexp(before)
    var ll = wsub(he, h)
    var inv = W_ZERO
    if ev:
        if not wgt(slope, W_ZERO):
            # log H falls in time at an event: no density there (the line search refuses such a step)
            row[unsafe_offset=0] = wneg(W_INF)
            return
        inv = wdiv(W_ONE, slope)
        ll = wadd(ll, wsub(wadd(level, wlog(slope)), tb[unsafe_offset=3 * k]))
    row[unsafe_offset=0] = wmul(wi, ll)
    var gh = wsub(W_ONE if ev else W_ZERO, h)
    var gz = wadd(gh, he)
    var hz = wsub(he, h)
    for a in range(p):  # covariates, ascending
        var za = z[unsafe_offset=i * p + a]
        row[unsafe_offset=1 + a] = wmul(wi, wmul(gz, za))
        for c in range(a, p):
            row[unsafe_offset=base + tri_index(big_p, a, c)] = wmul(
                wi, wmul(hz, wmul(za, z[unsafe_offset=i * p + c])))
        for j in range(k):  # small-loop(the baseline's parameters)
            var cross = wsub(wmul(he, tb[unsafe_offset=2 * k + j]), wmul(h, tb[unsafe_offset=j]))
            row[unsafe_offset=base + tri_index(big_p, a, cb_slot(p, s, j, k))] = wmul(wi, wmul(cross, za))
    for j in range(k):  # small-loop(the baseline's parameters)
        var at = cb_slot(p, s, j, k)
        var bj = tb[unsafe_offset=j]
        var dj = wmul(inv, tb[unsafe_offset=k + j])  # 0 for a censored row
        var ej = tb[unsafe_offset=2 * k + j]
        row[unsafe_offset=1 + at] = wmul(wi, wadd(wadd(wmul(gh, bj), wmul(he, ej)), dj))
        for l in range(j, k):
            var v = wsub(wmul(he, wmul(ej, tb[unsafe_offset=2 * k + l])), wmul(h, wmul(bj, tb[unsafe_offset=l])))
            v = wsub(v, wmul(dj, wmul(inv, tb[unsafe_offset=k + l])))
            row[unsafe_offset=base + tri_index(big_p, at, cb_slot(p, s, l, k))] = wmul(wi, v)


@always_inline
def cb_start_body(i: Int, t: WP64, entry: WP64, has_entry: Bool, e: WP64, w: WP64, codes: IP32, has_strata: Bool, k: Int,
                  dst: WP64):
    """Row i of the start's sums, 3 k + 1 words: its weighted event, weighted time at risk and 1 in its stratum's
    columns, then its event."""
    var width = 3 * k + 1
    var row = dst.unsafe_offset(i * width)
    for q in range(width):  # small-loop(the strata's columns)
        row[unsafe_offset=q] = W_ZERO
    var s = Int(codes[unsafe_offset=i]) if has_strata else 0
    var ev = not weq(e[unsafe_offset=i], W_ZERO)
    var span = t[unsafe_offset=i]
    if has_entry and wgt(entry[unsafe_offset=i], W_ZERO):
        span = wsub(span, entry[unsafe_offset=i])
    if ev:
        row[unsafe_offset=s] = w[unsafe_offset=i]
        row[unsafe_offset=3 * k] = W_ONE
    row[unsafe_offset=k + s] = wmul(w[unsafe_offset=i], span)
    row[unsafe_offset=2 * k + s] = W_ONE


@always_inline
def cb_event_key_body(i: Int, t: WP64, e: WP64, every: Bool, dst: WP64):
    """The sort key that puts the events first, by their times; `every`: each row's duration (module docstring)."""
    dst[unsafe_offset=i] = t[unsafe_offset=i] if every or not weq(e[unsafe_offset=i], W_ZERO) else W_INF


@always_inline
def cb_knot_rows(events: Int, n: Int) -> Int:
    """The rows whose durations place the default knots: the events, or all where there are at most four (lifelines'
    `_pre_fit_model`)."""
    return events if events > 4 else n


@always_inline
def cb_percentile_place(j: Int, k: Int, events: Int, mut part: UInt64) -> Int:
    """Percentile 5 + 90 j / (K - 1) of `events` sorted values: the value before it, and in `part` the part of the way
    to the next."""
    var share = wadd(wdiv(wint(5), wint(100)), wdiv(wmul(wdiv(wint(90), wint(100)), wint(j)), wint(k - 1)))
    var place = wmul(share, wint(events - 1))
    var lo = 0
    var hi = events - 1
    while lo < hi:  # small-loop(log2 of the events: the whole part, found by halving)
        var mid = (lo + hi + 1) // 2
        if wle(wint(mid), place):
            lo = mid
        else:
            hi = mid - 1
    part = wsub(place, wint(lo))
    return lo


@always_inline
def cb_knot_body(j: Int, k: Int, events: Int, keys: WP64, ids: IP32, dst: WP64):
    """Knot j from the sorted event times (module docstring): dst[j] its logarithm, dst[K + j] its time."""
    var part = W_ZERO
    var lo = cb_percentile_place(j, k, events, part)
    var a = keys[unsafe_offset=Int(ids[unsafe_offset=lo])]
    if lo + 1 < events:
        var b = keys[unsafe_offset=Int(ids[unsafe_offset=lo + 1])]
        a = wadd(a, wmul(part, wsub(b, a)))
    dst[unsafe_offset=j] = wlog(a)
    dst[unsafe_offset=k + j] = a


@always_inline
def cb_column_body(i: Int, z: WP64, p: Int, j: Int, dst: WP64):
    """Covariate j of row i, as a sort key."""
    dst[unsafe_offset=i] = z[unsafe_offset=i * p + j]


@always_inline
def cb_median_body(s: Int, bounds: IP32, keys: WP64, ids: IP32, dst: WP64):
    """The median of stratum s's keys: `ids` orders the rows by stratum, then by key; the mean of the two middle ones
    of an even count (pandas' describe)."""
    var lo = Int(bounds[unsafe_offset=s])
    var m = Int(bounds[unsafe_offset=s + 1]) - lo
    if m < 1:
        dst[unsafe_offset=s] = W_ZERO
        return
    var a = keys[unsafe_offset=Int(ids[unsafe_offset=lo + (m - 1) // 2])]
    if m % 2 == 0:
        var b = keys[unsafe_offset=Int(ids[unsafe_offset=lo + m // 2])]
        a = wadd(a, wdiv(wsub(b, a), wint(2)))
    dst[unsafe_offset=s] = a


@always_inline
def cb_log_cumulative_body[model: Int](t: UInt64, knots: WP64, k: Int, params: WP64, p: Int, s: Int) -> UInt64:
    """log H at time t and covariates 0 in stratum s; minus infinity at a time at or before 0."""
    if not wgt(t, W_ZERO):
        return wneg(W_INF)
    comptime if model == COX_BASELINE_PIECEWISE:
        var total = W_ZERO
        for j in range(k):  # small-loop(the intervals, ascending)
            var span = cb_within_body(j, t, knots, k)
            if not weq(span, W_ZERO):
                total = wadd(total, span if j == 0 else wmul(wexp(params[unsafe_offset=cb_slot(p, s, j, k)]), span))
        return wadd(params[unsafe_offset=p], wlog(total))
    var u = wlog(t)
    var level = W_ZERO
    for j in range(k):  # small-loop(the baseline's parameters, ascending)
        var value = W_ZERO
        var slope = W_ZERO
        cb_basis_body(j, u, knots, k, value, slope)
        level = wadd(level, wmul(params[unsafe_offset=cb_slot(p, s, j, k)], value))
    return level


@always_inline
def cb_cumulative_word(level: UInt64, eta: UInt64) -> UInt64:
    """exp(log H + eta), 0 where H is 0."""
    if weq(level, wneg(W_INF)):
        return W_ZERO
    return wexp(wadd(level, eta))


@always_inline
def cb_table_body[model: Int](cell: Int, times: WP64, strata: Int, knots: WP64, k: Int, b: WP64, p: Int, shifts: WP64,
                  hazard: WP64, cumulative: WP64, survival: WP64):
    """The baseline of one time and stratum (`cell` = time * strata + stratum) at the covariates' medians: `shifts` is
    their linear predictor in each stratum, in the units of the parameters `b`."""
    var s = cell % strata
    var t = times[unsafe_offset=cell // strata]
    var shift = shifts[unsafe_offset=s]
    var h = cb_cumulative_word(cb_log_cumulative_body[model](t, knots, k, b, p, s), shift)
    cumulative[unsafe_offset=cell] = h
    survival[unsafe_offset=cell] = wexp(wneg(h))
    var rate = W_ZERO
    if wgt(t, W_ZERO):
        comptime if model == COX_BASELINE_PIECEWISE:
            var at = cb_interval_body(t, knots, k)
            rate = wadd(b[unsafe_offset=p], shift)
            if at > 0:
                rate = wadd(rate, b[unsafe_offset=cb_slot(p, s, at, k)])
            rate = wexp(rate)
        else:
            var u = wlog(t)
            for j in range(k):  # small-loop(the baseline's parameters, ascending)
                var value = W_ZERO
                var slope = W_ZERO
                cb_basis_body(j, u, knots, k, value, slope)
                rate = wadd(rate, wmul(b[unsafe_offset=cb_slot(p, s, j, k)], slope))
            rate = wdiv(wmul(h, rate), t)
    hazard[unsafe_offset=cell] = rate


@always_inline
def cb_curve_body(i: Int, x: WP64, params: WP64, p: Int, codes: IP32, strata: Int, levels: WP64, nt: Int, m: Int,
                  want_survival: Bool, dst: WP64):
    """Row i's cumulative hazard or survival at the nt times (dst[c * m + i]), from log H at covariates 0 per time and
    stratum."""
    var eta = W_ZERO
    for j in range(p):  # covariates, ascending
        eta = wadd(eta, wmul(x[unsafe_offset=i * p + j], params[unsafe_offset=j]))
    var s = Int(codes[unsafe_offset=i]) if strata > 1 else 0
    for c in range(nt):  # the times
        var h = cb_cumulative_word(levels[unsafe_offset=c * strata + s], eta)
        dst[unsafe_offset=c * m + i] = wexp(wneg(h)) if want_survival else h


@always_inline
def cb_standardize_body(i: Int, x: WP64, mean: WP64, std: WP64, z: WP64, p: Int):
    for j in range(p):  # covariates
        z[unsafe_offset=i * p + j] = wdiv(wsub(x[unsafe_offset=i * p + j], mean[unsafe_offset=j]), std[unsafe_offset=j])


@always_inline
def cb_eta_body(i: Int, z: WP64, b: WP64, p: Int, dst: WP64):
    var eta = W_ZERO
    for j in range(p):  # covariates, ascending
        eta = wadd(eta, wmul(z[unsafe_offset=i * p + j], b[unsafe_offset=j]))
    dst[unsafe_offset=i] = eta


@always_inline
def cb_score_body(i: Int, rows: WP64, width: Int, big_p: Int, dst: WP64):
    """Row i's gradient, taken from its work row (the sandwich variance's scores)."""
    for q in range(big_p):  # the parameters
        dst[unsafe_offset=i * big_p + q] = rows[unsafe_offset=i * width + 1 + q]


# ================================================================ the requests


struct CoxBaselineRequest(Copyable, Movable):
    """A fit: survival/run.mojo `CoxFitRequest` (its outputs of P parameters, in the covariates' units: out_hess the
    naive variance, out_variance the published one, out_grad the gradient in standardized units) and the baseline."""
    var fit: CoxFitRequest
    var model: Int
    var k: Int          # a stratum's baseline functions: the shared constant and k - 1 of its own
    var knots: Int     # K knots or K - 1 breakpoints on the time axis; written by the fit when not given
    var knots_given: Bool
    var timeline: Int   # the caller's times, ascending (0 words: the unique durations)
    var timeline_count: Int
    var start: Int      # P start words, or 0

    def __init__(out self, var fit: CoxFitRequest, model: Int, k: Int):
        self.fit = fit^
        self.model = model
        self.k = k
        self.knots = 0
        self.knots_given = False
        self.timeline = 0
        self.timeline_count = 0
        self.start = 0

    def parameters(self) -> Int:
        return cb_parameters(self.fit.p, self.strata(), self.k)

    def strata(self) -> Int:
        return self.fit.k if self.fit.has_strata else 1

    def write(self) -> Words:
        var w = Words(RUN_COX_BASELINE_FIT)
        self.fit.put_fields(w)
        w.put(self.model)
        w.put(self.k)
        w.put(self.knots)
        w.putb(self.knots_given)
        w.put(self.timeline)
        w.put(self.timeline_count)
        w.put(self.start)
        return w^

    @staticmethod
    def read(mut r: WordReader) raises -> CoxBaselineRequest:
        var fit = CoxFitRequest.read(r)
        var model = r.int()
        var q = CoxBaselineRequest(fit^, model, r.int())
        q.knots = r.int()
        q.knots_given = r.flag()
        q.timeline = r.int()
        q.timeline_count = r.int()
        q.start = r.int()
        return q^


struct CoxCurveRequest(Copyable, Movable):
    """A fitted parametric model's cumulative hazards or survival at nt times for m rows of p covariates."""
    var m: Int
    var p: Int
    var x: Int
    var params: Int     # the slopes, then the baseline's parameters a stratum
    var model: Int
    var k: Int
    var knots: Int      # on the time axis
    var strata: Int
    var codes: Int
    var times: Int
    var nt: Int
    var want_survival: Bool
    var dst: Int

    def __init__(out self):
        self.m = 0
        self.p = 0
        self.x = 0
        self.params = 0
        self.model = 0
        self.k = 0
        self.knots = 0
        self.strata = 1
        self.codes = 0
        self.times = 0
        self.nt = 0
        self.want_survival = False
        self.dst = 0

    def write(self) -> Words:
        var w = Words(RUN_COX_BASELINE_CURVE)
        w.put(self.m)
        w.put(self.p)
        w.put(self.x)
        w.put(self.params)
        w.put(self.model)
        w.put(self.k)
        w.put(self.knots)
        w.put(self.strata)
        w.put(self.codes)
        w.put(self.times)
        w.put(self.nt)
        w.putb(self.want_survival)
        w.put(self.dst)
        return w^

    @staticmethod
    def read(mut r: WordReader) raises -> CoxCurveRequest:
        var q = CoxCurveRequest()
        q.m = r.int()
        q.p = r.int()
        q.x = r.int()
        q.params = r.int()
        q.model = r.int()
        q.k = r.int()
        q.knots = r.int()
        q.strata = r.int()
        q.codes = r.int()
        q.times = r.int()
        q.nt = r.int()
        q.want_survival = r.flag()
        q.dst = r.int()
        return q^


def cb_model_knots(model: Int, k: Int, knots: Int) -> List[Float64]:
    """The knots as the bodies read them: a spline's in log time, breakpoints as they are."""
    var count = k if model == COX_BASELINE_SPLINE else k - 1
    var made = List[Float64](length=max(count, 1), fill=0.0)
    for j in range(count):  # small-loop(the knots)
        var t = fp(knots)[unsafe_offset=j]
        made[j] = logd(t) if model == COX_BASELINE_SPLINE else t
    return made^


# ================================================================ the Newton driver (both columns)


trait BaselineColumn:
    """What the fit needs from a column. The parameters are the p slopes (none for the null model), then the
    baseline's."""

    def prepare(mut self) raises:
        """The standardized covariates and the start's sums; the knots where they are not given; the rows' time part."""
        ...

    def start_sum(self, q: Int) -> Float64:
        """Sum q of the 3 strata + 1 of `cb_start_body`, after `prepare`."""
        ...

    def evaluate(mut self, theta: List[Float64], covariates: Bool) raises -> CoxStep:
        ...

    def sandwich(mut self, theta: List[Float64], naive: List[Float64]) raises -> List[Float64]:
        """The robust variance in standardized units, the scores at `theta` summed per cluster where one is given."""
        ...

    def finish(mut self, theta: List[Float64]) raises:
        """The baseline's tables at the timeline and the covariates' medians, and the concordance, into the request's
        buffers."""
        ...


struct BaselineFit(Movable):
    var theta: List[Float64]
    var step: CoxStep
    var iterations: Int
    var converged: Bool

    def __init__(out self, var theta: List[Float64], var step: CoxStep, iterations: Int, converged: Bool):
        self.theta = theta^
        self.step = step^
        self.iterations = iterations
        self.converged = converged


def _finite(ll: Float64) -> Bool:
    return abs(ll) < 1.0e308


def _direction(step: CoxStep, big_p: Int) raises -> List[Float64]:
    """d with (-H + mu I) d = g (module docstring THE FIT)."""
    var largest = 0.0
    for j in range(big_p):  # small-loop(P: the diagonal)
        largest = max(largest, abs(step.hess[j * big_p + j]))
    if not (largest > 0.0):
        largest = 1.0
    var mu = 0.0
    for tried in range(21):  # small-loop(the damping tries)
        var factor = List[Float64](length=big_p * big_p, fill=0.0)
        for q in range(big_p * big_p):  # small-loop(P x P)
            factor[q] = -step.hess[q]
        for j in range(big_p):  # small-loop(P: the diagonal)
            factor[j * big_p + j] += mu
        if chol_factor64(factor, big_p, big_p) == 0:
            var d = step.grad.copy()
            chol_solve64(factor, big_p, big_p, d)
            return d^
        mu = mul(largest, 1.0e-8) if tried == 0 else mul(mu, 10.0)
    raise Error("ValueError: CoxPHFitter: the Hessian of the log-likelihood could not be made negative definite "
                + "(convergence halted); the covariates may be collinear: try a penalizer")


def _newton[C: BaselineColumn](mut column: C, var theta: List[Float64], covariates: Bool, pen: List[Float64], l1: Float64,
                               sharp: Float64, precision: Float64, r_precision: Float64,
                               max_steps: Int) raises -> BaselineFit:
    """One maximization from `theta` (module docstring THE FIT). `pen`: the penalty of every parameter, times the
    weights' total."""
    var big_p = len(theta)
    var step = column.evaluate(theta, covariates)
    cox_penalize(step, theta, pen, l1, sharp, big_p, 1)
    if not _finite(step.loglik):
        raise Error("ValueError: CoxPHFitter: the log-likelihood is not finite at the starting point")
    var it = 0
    while it < max_steps:  # driver-loop: over Newton iterations
        it += 1
        var d = _direction(step, big_p)
        var norm2 = 0.0
        var decrement = 0.0
        for q in range(big_p):  # small-loop(P: parameters)
            norm2 += mul(d[q], d[q])
            decrement += mul(step.grad[q], d[q])
        # a small step is taken, then the fit stops: the variance is the Hessian at the returned parameters
        var last = sqrtd(norm2) < precision or 0.5 * decrement < precision
        var t = 1.0
        var accepted = False
        for _ in range(31):  # driver-loop: over the line search's halvings
            var candidate = List[Float64](length=big_p, fill=0.0)
            for q in range(big_p):  # small-loop(P: parameters)
                candidate[q] = theta[q] + mul(t, d[q])
            var tried = column.evaluate(candidate, covariates)
            cox_penalize(tried, candidate, pen, l1, sharp, big_p, 1)
            if _finite(tried.loglik) and tried.loglik >= step.loglik:
                var change = tried.loglik - step.loglik
                if step.loglik != 0.0:
                    change = change / abs(step.loglik)
                theta = candidate^
                step = tried^
                accepted = True
                if change < r_precision:
                    last = True
                break
            if last:
                break  # a small step that rounding lowers: the parameters before it stay
            t = mul(t, 0.5)
        if last:
            return BaselineFit(theta^, step^, it, True)
        if not accepted:
            break
    return BaselineFit(theta^, step^, it, False)


def _maximize[C: BaselineColumn](mut column: C, var theta: List[Float64], covariates: Bool, pen: List[Float64],
                                 f: CoxFitRequest) raises -> BaselineFit:
    """`_newton` once, or with an L1 term once per sharpness, each from the one before (module docstring)."""
    var any_pen = False
    for q in range(len(pen)):  # small-loop(P: the parameters)
        if pen[q] != 0.0:
            any_pen = True
    var l1 = f.l1_ratio
    var sharp = 8.0 if any_pen and l1 > 0.0 else 2048.0
    var fit = _newton(column, theta^, covariates, pen, l1, sharp, f.precision, f.r_precision, f.max_steps)
    while sharp < 2048.0:  # driver-loop: over the L1 term's sharpness (module docstring)
        sharp = mul(sharp, 4.0)
        var before = fit.iterations
        fit = _newton(column, fit.theta.copy(), covariates, pen, l1, sharp, f.precision, f.r_precision, f.max_steps)
        fit.iterations += before
    return fit^


def cox_baseline_fit[C: BaselineColumn](mut column: C, r: CoxBaselineRequest) raises:
    """The whole fit on either column (module docstring THE FIT) and its published words."""
    column.prepare()
    var p = r.fit.p
    var strata = r.strata()
    var k = r.k
    var big_p = r.parameters()
    var total_weight = fp(r.fit.out_scalars)[unsafe_offset=COX_OUT_EVENTS]  # the weights' total (`prepare`)
    var mean = fp(r.fit.out_mean)
    var std = fp(r.fit.out_std)
    # the null model: the constant, then the strata's own parameters
    var events = 0.0
    var at_risk = 0.0
    var phi = List[Float64](length=big_p - p, fill=0.0)
    for s in range(strata):  # small-loop(the strata)
        var own = column.start_sum(s)
        if not (own > 0.0):
            raise Error("ValueError: CoxPHFitter: a spline or piecewise baseline needs an observed event in every "
                        + "stratum")
        events += own
        at_risk += column.start_sum(strata + s)
        if r.model == COX_BASELINE_SPLINE:
            phi[cb_slot(0, s, 1, k)] = 1.0
    phi[0] = logd(events / at_risk)
    # the penalties: p + (K - 1) strata of them, none for the constant
    var pen = List[Float64](length=big_p, fill=0.0)
    var null_pen = List[Float64](length=big_p - p, fill=0.0)
    var pp = fp(r.fit.pen)
    for q in range(big_p):  # small-loop(P: the parameters)
        if q == p:
            continue
        pen[q] = mul(total_weight, pp[unsafe_offset=q if q < p else q - 1])
        if q > p:
            null_pen[q - p] = pen[q]
    var null = _maximize(column, phi^, False, null_pen, r.fit)
    var theta = List[Float64](length=big_p, fill=0.0)
    var b0 = fp(r.fit.beta0)
    for j in range(p):  # small-loop(p: the slopes)
        theta[j] = b0[unsafe_offset=j]
    for q in range(big_p - p):  # small-loop(the baseline's parameters)
        theta[p + q] = null.theta[q]
    if r.start != 0:
        for q in range(big_p):  # small-loop(P: the caller's start, its constant at covariates of 0)
            theta[q] = fp(r.start)[unsafe_offset=q]
        for j in range(p):  # small-loop(p: the slopes)
            theta[p] += mul(theta[j], mean[unsafe_offset=j] / std[unsafe_offset=j])
    var fit = _maximize(column, theta^, True, pen, r.fit)
    var factor = List[Float64](length=big_p * big_p, fill=0.0)
    for q in range(big_p * big_p):  # small-loop(P x P)
        factor[q] = -fit.step.hess[q]
    if chol_factor64(factor, big_p, big_p) != 0:
        raise Error("ValueError: CoxPHFitter: the Hessian at the fitted parameters is not negative definite; the "
                    + "standard errors are undefined (the covariates may be collinear, or an interval between two "
                    + "breakpoints may hold no time at risk)")
    var naive = chol_inverse64(factor, big_p)
    var robust = r.fit.robust or r.fit.has_cluster
    var scaled = column.sandwich(fit.theta, naive) if robust else naive.copy()
    # the published units: the slopes over their standard deviations; the centring moves into the constant
    var jacobian = List[Float64](length=big_p * big_p, fill=0.0)
    var shift = 0.0
    var bo = fp(r.fit.out_beta)
    var go = fp(r.fit.out_grad)
    for j in range(p):  # small-loop(p: the slopes)
        bo[unsafe_offset=j] = fit.theta[j] / std[unsafe_offset=j]
        jacobian[j * big_p + j] = 1.0 / std[unsafe_offset=j]
        jacobian[p * big_p + j] = -(mean[unsafe_offset=j] / std[unsafe_offset=j])
        shift += mul(bo[unsafe_offset=j], mean[unsafe_offset=j])
    for at in range(p, big_p):  # small-loop(the baseline's parameters)
        jacobian[at * big_p + at] = 1.0
        bo[unsafe_offset=at] = fit.theta[at]
    bo[unsafe_offset=p] = fit.theta[p] - shift
    for q in range(big_p):  # small-loop(P: parameters)
        go[unsafe_offset=q] = fit.step.grad[q]
    _congruence(jacobian, naive, big_p, fp(r.fit.out_hess))
    _congruence(jacobian, scaled, big_p, fp(r.fit.out_variance))
    var out = fp(r.fit.out_scalars)
    column.finish(fit.theta)
    out[unsafe_offset=COX_OUT_LOGLIK] = fit.step.loglik
    out[unsafe_offset=COX_OUT_LL_NULL] = null.step.loglik
    out[unsafe_offset=COX_OUT_EVENTS] = column.start_sum(3 * strata)
    out[unsafe_offset=COX_OUT_ITERATIONS] = Float64(fit.iterations)
    out[unsafe_offset=COX_OUT_CONVERGED] = 1.0 if fit.converged else 0.0


def _congruence(a: List[Float64], v: List[Float64], m: Int, dst: F64P):
    """A V A^T (m x m) into dst."""
    var av = List[Float64](length=m * m, fill=0.0)
    for r in range(m):  # small-loop(P x P x P)
        for c in range(m):
            var acc = 0.0
            for q in range(m):
                acc += mul(a[r * m + q], v[q * m + c])
            av[r * m + c] = acc
    for r in range(m):  # small-loop(P x P x P)
        for c in range(m):
            var acc = 0.0
            for q in range(m):
                acc += mul(av[r * m + q], a[c * m + q])
            dst[unsafe_offset=r * m + c] = acc


def cb_check_knots(model: Int, k: Int, knots: List[Float64]) raises:
    """The knots or breakpoints ascend (a repeated percentile makes no spline)."""
    var count = k if model == COX_BASELINE_SPLINE else k - 1
    for j in range(1, count):  # small-loop(the knots)
        if not (knots[j] > knots[j - 1]):
            raise Error("ValueError: CoxPHFitter: the baseline's knots fall together (too few distinct event times for "
                        + String(k) + " knots): give fewer, or give knots")


def cb_stratum_places(start: List[Float64], strata: Int) -> List[Int32]:
    """The first place of each stratum's rows in a (stratum, ..) order, and n, from the start's sums."""
    var places = List[Int32](length=strata + 1, fill=Int32(0))
    for s in range(strata):  # small-loop(the strata)
        places[s + 1] = places[s] + Int32(Int(start[2 * strata + s]))
    return places^


def cb_shifts(medians: List[Float64], theta: List[Float64], p: Int, strata: Int) -> List[Float64]:
    """The linear predictor of each stratum's medians (`medians` = p x strata, standardized units)."""
    var shifts = List[Float64](length=strata, fill=0.0)
    for s in range(strata):  # small-loop(strata x p)
        for j in range(p):
            shifts[s] += mul(theta[j], medians[j * strata + s])
    return shifts^


# ================================================================ the host column


struct HostBaseline(BaselineColumn, Movable):
    """The fit's host column: its prepared rows and work words, allocated once."""
    var r: CoxBaselineRequest
    var width: Int
    var knots: List[Float64]
    var z: List[Float64]
    var time: List[Float64]
    var rows: List[Float64]
    var start: List[Float64]

    def __init__(out self, var r: CoxBaselineRequest):
        var big_p = r.parameters()
        self.width = 1 + big_p + tri_count(big_p)
        self.knots = List[Float64](length=2 * r.k, fill=0.0)  # `cb_knot_body`'s words
        self.z = List[Float64](length=max(r.fit.n * r.fit.p, 1), fill=0.0)
        self.time = List[Float64](length=r.fit.n * cb_time_width(r.k), fill=0.0)
        self.rows = List[Float64](length=r.fit.n * self.width, fill=0.0)
        self.start = List[Float64](length=3 * r.strata() + 1, fill=0.0)
        self.r = r^

    def start_sum(self, q: Int) -> Float64:
        return self.start[q]

    def prepare(mut self) raises:
        var f = self.r.fit.copy()
        var n = f.n
        var p = f.p
        var k = self.r.k
        var strata = self.r.strata()
        var has_strata = f.has_strata
        var has_entry = f.has_entry
        var moments = column_moments(fp(f.x), n, p)
        var mean = moments[0].copy()
        var std = moments[1].copy()
        for j in range(p):  # small-loop(p: covariates)
            fp(f.out_mean)[unsafe_offset=j] = mean[j]
            fp(f.out_std)[unsafe_offset=j] = std[j]
        check_moments(fp(f.out_std), p)
        var xw = wp(f.x)
        var mw = wp(f.out_mean)
        var sw = wp(f.out_std)
        var zw = words_of(self.z)
        var tw = wp(f.t)
        var ew = wp(f.e)
        var nw = wp(f.entry)
        var ww = wp(f.w)
        var cp = ip(f.codes)
        var columns = 3 * strata + 1
        var first = List[Float64](length=n * columns, fill=0.0)
        var fw = words_of(first)
        var units = tasks_for(n, n * (8 * p + columns))
        var chunk = host_predict_chunk(n, units)

        def rows(unit: Int) {imm n, imm p, imm chunk, imm xw, imm mw, imm sw, imm zw, imm tw, imm nw, imm has_entry,
                             imm ew, imm ww, imm cp, imm has_strata, imm strata, imm fw}:
            for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
                cb_standardize_body(i, xw, mw, sw, zw, p)
                cb_start_body(i, tw, nw, has_entry, ew, ww, cp, has_strata, strata, fw)

        host_parallelize(rows, units)
        fixed_column_sums(floats_of(first), n, columns, floats_of(self.start))
        _ = len(first)
        var weight = List[Float64](length=1, fill=0.0)
        fixed_column_sums(fp(f.w), n, 1, floats_of(weight))
        fp(f.out_scalars)[unsafe_offset=COX_OUT_EVENTS] = weight[0]
        if self.r.knots_given:
            self.knots = cb_model_knots(self.r.model, k, self.r.knots)
        elif self.r.model == COX_BASELINE_SPLINE:
            self._percentiles(Int(self.start[3 * strata]))
        cb_check_knots(self.r.model, k, self.knots)
        var kw = words_of(self.knots)
        var dst = words_of(self.time)
        var model = self.r.model
        var t_units = tasks_for(n, n * (64 + 32 * k))
        var t_chunk = host_predict_chunk(n, t_units)

        def times(unit: Int) {imm n, imm t_chunk, imm model, imm tw, imm nw, imm has_entry, imm kw, imm k, imm dst}:
            if model == COX_BASELINE_PIECEWISE:  # the body is chosen once a task
                for i in range(unit * t_chunk, min((unit + 1) * t_chunk, n)):  # this task's rows
                    cb_time_body[COX_BASELINE_PIECEWISE](i, tw, nw, has_entry, kw, k, dst)
            else:
                for i in range(unit * t_chunk, min((unit + 1) * t_chunk, n)):  # this task's rows
                    cb_time_body[COX_BASELINE_SPLINE](i, tw, nw, has_entry, kw, k, dst)

        host_parallelize(times, t_units)

    def _percentiles(mut self, events: Int) raises:
        """The default knots, in log time, and on the time axis into the request's buffer."""
        var f = self.r.fit.copy()
        var n = f.n
        var k = self.r.k
        if events < 1:
            raise Error("ValueError: CoxPHFitter: a spline or piecewise baseline needs an observed event in every "
                        + "stratum")
        var keys = List[Float64](length=n, fill=0.0)
        var kw = words_of(keys)
        var tw = wp(f.t)
        var ew = wp(f.e)
        var rows = cb_knot_rows(events, n)
        var every = rows != events
        var units = tasks_for(n, n)
        var chunk = host_predict_chunk(n, units)

        def key(unit: Int) {imm n, imm chunk, imm tw, imm ew, imm every, imm kw}:
            for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
                cb_event_key_body(i, tw, ew, every, kw)

        host_parallelize(key, units)
        var ids = narrow_ids(sort_ids(floats_of(keys), n))
        for j in range(k):  # small-loop(the knots)
            cb_knot_body(j, k, rows, kw, ids_of(ids), words_of(self.knots))
        _ = len(keys)
        _ = len(ids)
        for j in range(k):  # small-loop(the knots)
            fp(self.r.knots)[unsafe_offset=j] = self.knots[k + j]

    def evaluate(mut self, theta: List[Float64], covariates: Bool) raises -> CoxStep:
        self._rows(theta, covariates)
        var big_p = len(theta)
        var width = 1 + big_p + tri_count(big_p)
        var sums = List[Float64](length=width, fill=0.0)
        fixed_column_sums(floats_of(self.rows), self.r.fit.n, width, floats_of(sums))
        var step = cox_step_from_sums(words_of(sums), big_p)
        _ = len(sums)
        return step^

    def _rows(mut self, theta: List[Float64], covariates: Bool):
        var f = self.r.fit.copy()
        var n = f.n
        var p = f.p if covariates else 0
        var big_p = len(theta)
        var width = 1 + big_p + tri_count(big_p)
        var model = self.r.model
        var k = self.r.k
        var has_strata = f.has_strata
        var zw = words_of(self.z)
        var tb = words_of(self.time)
        var cp = ip(f.codes)
        var ew = wp(f.e)
        var ww = wp(f.w)
        var bw = words_of(theta)
        var dst = words_of(self.rows)
        var units = tasks_for(n, n * (4 * width + 96))
        var chunk = host_predict_chunk(n, units)

        def body(unit: Int) {imm n, imm chunk, imm model, imm zw, imm p, imm tb, imm k, imm cp, imm has_strata, imm ew,
                             imm ww, imm bw, imm big_p, imm width, imm dst}:
            if model == COX_BASELINE_PIECEWISE:  # the body is chosen once a task
                for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
                    cb_row_body[COX_BASELINE_PIECEWISE](i, zw, p, tb, k, cp, has_strata, ew, ww, bw, big_p, width, dst)
            else:
                for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
                    cb_row_body[COX_BASELINE_SPLINE](i, zw, p, tb, k, cp, has_strata, ew, ww, bw, big_p, width, dst)

        host_parallelize(body, units)
        _ = len(theta)

    def sandwich(mut self, theta: List[Float64], naive: List[Float64]) raises -> List[Float64]:
        self._rows(theta, True)
        var f = self.r.fit.copy()
        var n = f.n
        var big_p = len(theta)
        var width = self.width
        var scores = List[Float64](length=n * big_p, fill=0.0)
        var rw = words_of(self.rows)
        var sw = words_of(scores)
        var units = tasks_for(n, n * big_p)
        var chunk = host_predict_chunk(n, units)

        def take(unit: Int) {imm n, imm chunk, imm rw, imm width, imm big_p, imm sw}:
            for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
                cb_score_body(i, rw, width, big_p, sw)

        host_parallelize(take, units)
        return _host_sandwich(scores, n, big_p, I32P(unsafe_from_address=f.cluster), f.has_cluster, f.n_clusters, naive)

    def _median_shifts(mut self, theta: List[Float64]) raises -> List[Float64]:
        """theta's linear predictor at the covariates' medians of each stratum's rows (module docstring)."""
        var f = self.r.fit.copy()
        var n = f.n
        var p = f.p
        var strata = self.r.strata()
        var places = cb_stratum_places(self.start, strata)
        var bp = ids_of(places)
        var codes = I32P(unsafe_from_address=f.codes)
        var zw = words_of(self.z)
        var units = tasks_for(p, p * n * 16)
        var medians = List[Float64](length=p * strata, fill=0.0)
        var mw = words_of(medians)

        def column(unit: Int) {imm p, imm units, imm n, imm strata, imm bp, imm codes, imm zw, imm mw}:
            var keys = List[Float64](length=n, fill=0.0)
            var kw = words_of(keys)
            var chunk = host_predict_chunk(p, units)
            for j in range(unit * chunk, min((unit + 1) * chunk, p)):  # this task's covariates
                for i in range(n):  # the column's rows
                    cb_column_body(i, zw, p, j, kw)
                var order = sort_ids(floats_of(keys), n)
                if strata > 1:
                    order = stable_by_code(order, codes, strata)
                var ids = narrow_ids(order)
                var idp = ids_of(ids)
                for s in range(strata):  # small-loop(the strata)
                    cb_median_body(s, bp, kw, idp, mw.unsafe_offset(j * strata))
                _ = len(ids)
            _ = len(keys)

        host_parallelize(column, units)
        _ = len(places)
        return cb_shifts(medians, theta, p, strata)

    def finish(mut self, theta: List[Float64]) raises:
        var f = self.r.fit.copy()
        var n = f.n
        var p = f.p
        var strata = self.r.strata()
        var count = self.r.timeline_count
        var times = fp(f.out_times)
        if count > 0:
            unsafe_memcpy(dest=times, src=fp(self.r.timeline), count=count)
        else:
            var ids = sort_ids(fp(f.t), n)
            var starts = segments(fp(f.t), ids)
            count = len(starts) - 1
            var idp = places_of(ids)
            var stp = places_of(starts)
            var t = fp(f.t)
            var u_units = tasks_for(count, count)
            var u_chunk = host_predict_chunk(count, u_units)

            def uniq(unit: Int) {imm count, imm u_chunk, imm times, imm t, imm idp, imm stp}:
                for c in range(unit * u_chunk, min((unit + 1) * u_chunk, count)):  # this task's unique durations
                    times[unsafe_offset=c] = t[unsafe_offset=idp[unsafe_offset=stp[unsafe_offset=c]]]

            host_parallelize(uniq, u_units)
            _ = len(ids)
            _ = len(starts)
        fp(f.out_scalars)[unsafe_offset=COX_OUT_TIMES] = Float64(count)
        var cells = count * strata
        var model = self.r.model
        var k = self.r.k
        var tw = wp(f.out_times)
        var kw = words_of(self.knots)
        var bw = words_of(theta)
        var hw = wp(f.out_hazard)
        var cw = wp(f.out_cumulative)
        var sw = wp(f.out_survival)
        var shifts = self._median_shifts(theta)
        var mw = words_of(shifts)
        var units = tasks_for(cells, cells * (96 + 32 * k))
        var chunk = host_predict_chunk(cells, units)

        def table(unit: Int) {imm cells, imm chunk, imm model, imm tw, imm strata, imm kw, imm k, imm bw, imm p, imm mw,
                              imm hw, imm cw, imm sw}:
            if model == COX_BASELINE_PIECEWISE:  # the body is chosen once a task
                for cell in range(unit * chunk, min((unit + 1) * chunk, cells)):  # this task's times and strata
                    cb_table_body[COX_BASELINE_PIECEWISE](cell, tw, strata, kw, k, bw, p, mw, hw, cw, sw)
            else:
                for cell in range(unit * chunk, min((unit + 1) * chunk, cells)):  # this task's times and strata
                    cb_table_body[COX_BASELINE_SPLINE](cell, tw, strata, kw, k, bw, p, mw, hw, cw, sw)

        host_parallelize(table, units)
        _ = len(shifts)
        _ = len(theta)
        fp(f.out_scalars)[unsafe_offset=COX_OUT_CINDEX] = self._concordance(theta)

    def _concordance(mut self, theta: List[Float64]) raises -> Float64:
        """lifelines' concordance of the partial hazards: the pairs within each stratum (survival/run.mojo
        `cox_fit_host`)."""
        var f = self.r.fit.copy()
        var n = f.n
        var p = f.p
        var eta = List[Float64](length=n, fill=0.0)
        var zw = words_of(self.z)
        var bw = words_of(theta)
        var dst = words_of(eta)
        var units = tasks_for(n, n * p)
        var chunk = host_predict_chunk(n, units)

        def body(unit: Int) {imm n, imm chunk, imm zw, imm bw, imm p, imm dst}:
            for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
                cb_eta_body(i, zw, bw, p, dst)

        host_parallelize(body, units)
        _ = len(theta)
        var risk = floats_of(eta)
        if self.r.strata() < 2:
            var c = pair_counts(fp(f.t), fp(f.e), risk, risk, False, n, 0.0).cindex()
            _ = len(eta)
            return c
        # the rows by stratum: the codes as float64 keys, sorted, then each stratum's rows side by side
        var keys = List[Float64](length=n, fill=0.0)
        var kp = floats_of(keys)
        var cp = ip(f.codes)
        var k_units = tasks_for(n, n)
        var k_chunk = host_predict_chunk(n, k_units)

        def code(unit: Int) {imm n, imm k_chunk, imm kp, imm cp}:
            for i in range(unit * k_chunk, min((unit + 1) * k_chunk, n)):  # this task's rows
                kp[unsafe_offset=i] = Float64(Int(cp[unsafe_offset=i]))

        host_parallelize(code, k_units)
        var ids = sort_ids(kp, n)
        var bounds = segments(kp, ids)
        var by_stratum = List[Float64](length=3 * n, fill=0.0)
        var sp = floats_of(by_stratum)
        var idp = places_of(ids)
        var t = fp(f.t)
        var e = fp(f.e)

        def gather(unit: Int) {imm n, imm k_chunk, imm sp, imm idp, imm t, imm e, imm risk}:
            for q in range(unit * k_chunk, min((unit + 1) * k_chunk, n)):  # this task's sorted places
                var i = idp[unsafe_offset=q]
                sp[unsafe_offset=q] = t[unsafe_offset=i]
                sp[unsafe_offset=n + q] = e[unsafe_offset=i]
                sp[unsafe_offset=2 * n + q] = risk[unsafe_offset=i]

        host_parallelize(gather, k_units)
        _ = len(ids)
        _ = len(eta)
        _ = len(keys)
        var total = PairCounts()
        for s in range(len(bounds) - 1):  # driver-loop: over the strata (one concordance count each)
            var lo = bounds[s]
            var m = bounds[s + 1] - lo
            if m < 2:
                continue
            var rk = sp.unsafe_offset(2 * n + lo)
            var pc = pair_counts(sp.unsafe_offset(lo), sp.unsafe_offset(n + lo), rk, rk, False, m, 0.0)
            for c in range(PC_WORDS):  # small-loop(the six count words, in stratum order)
                total.values[c] += pc.values[c]
        _ = len(by_stratum)
        return total.cindex()


def cox_baseline_fit_host(var r: CoxBaselineRequest) raises:
    """RUN_COX_BASELINE_FIT on the host column."""
    var column = HostBaseline(r.copy())
    cox_baseline_fit(column, r)
    _ = column^


def cox_baseline_curve_host(r: CoxCurveRequest):
    """RUN_COX_BASELINE_CURVE on the host column: log H at covariates 0 per time and stratum, then one row a unit."""
    var knots = cb_model_knots(r.model, r.k, r.knots)
    var cells = r.nt * r.strata
    var levels = List[Float64](length=max(cells, 1), fill=0.0)
    var lw = words_of(levels)
    var kw = words_of(knots)
    var tw = wp(r.times)
    var bw = wp(r.params)
    var p = r.p
    var model = r.model
    var k = r.k
    var strata = r.strata
    var units = tasks_for(cells, cells * (64 + 32 * k))
    var chunk = host_predict_chunk(cells, units)

    def level(unit: Int) {imm cells, imm chunk, imm tw, imm strata, imm model, imm kw, imm k, imm bw, imm p, imm lw}:
        if model == COX_BASELINE_PIECEWISE:  # the body is chosen once a task
            for c in range(unit * chunk, min((unit + 1) * chunk, cells)):  # this task's times and strata
                lw[unsafe_offset=c] = cb_log_cumulative_body[COX_BASELINE_PIECEWISE](tw[unsafe_offset=c // strata], kw, k, bw, p,
                                                                                     c % strata)
        else:
            for c in range(unit * chunk, min((unit + 1) * chunk, cells)):  # this task's times and strata
                lw[unsafe_offset=c] = cb_log_cumulative_body[COX_BASELINE_SPLINE](tw[unsafe_offset=c // strata], kw, k, bw, p,
                                                                                  c % strata)

    host_parallelize(level, units)
    var m = r.m
    var nt = r.nt
    var want = r.want_survival
    var xw = wp(r.x)
    var cp = ip(r.codes)
    var dst = wp(r.dst)
    var m_units = tasks_for(m, m * (p + 32 * nt))
    var m_chunk = host_predict_chunk(m, m_units)

    def rows(unit: Int) {imm m, imm m_chunk, imm xw, imm bw, imm p, imm cp, imm strata, imm lw, imm nt, imm want, imm dst}:
        for i in range(unit * m_chunk, min((unit + 1) * m_chunk, m)):  # this task's rows
            cb_curve_body(i, xw, bw, p, cp, strata, lw, nt, m, want, dst)

    host_parallelize(rows, m_units)
    _ = len(levels)
    _ = len(knots)


def cox_baseline_run_host(address: Int, count: Int) raises -> Bool:
    """RUN of a request of this module on the host column; False for another module's."""
    var reader = WordReader(address, count)
    if reader.op() == RUN_COX_BASELINE_FIT:
        cox_baseline_fit_host(CoxBaselineRequest.read(reader))
        return True
    if reader.op() == RUN_COX_BASELINE_CURVE:
        cox_baseline_curve_host(CoxCurveRequest.read(reader))
        return True
    return False
