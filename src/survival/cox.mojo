# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The Cox proportional hazards model (lane survival-2, 2026-11-29; one body for the host and device columns, left
truncation, lifelines' penalty scale: lane survival-3), as lifelines 0.27 `CoxPHFitter` with the Breslow baseline.

STANDARDIZED FIT (lifelines'). Every covariate is centred by its mean and divided by its standard deviation (ddof 1)
before the fit; the penalty applies to the standardized coefficients beta; the published coefficients are
beta / std, the naive variance -H^-1 / (std std^T) (H the penalized Hessian of the last step), the partial hazard
exp((x - mean) . params) = exp(x_std . beta).

THE PARTIAL LIKELIHOOD. Rows are ordered by stratum, then time descending, then row index ascending (`cox_prepare`,
once per fit). A TIE GROUP is the rows of one (stratum, time); the risk set of a group is every row of its stratum at or
before the group's end in that order (time >= t), minus, with left truncation (`entry`), every row of the stratum whose
entry time is >= t: a subject is at risk on (entry, duration] (the counting-process risk set of R's `coxph` and of
left truncation; an entry at or after its own duration is refused by the door). With the risk sums R0 = sum w e^eta,
R1 = sum w e^eta x, R2 = sum w e^eta x x^T, the tie group's events' sums G0, G1, G2 of the same terms, Dw the weighted
events, m their count and the events' sums of w x and w eta:
  Efron (lifelines' only method):  for l = 0 .. m - 1, phi = l / m, D. = R. - phi G.:
      loglik += sum w eta - (Dw / m) sum_l log D0
      grad   += sum w x   - (Dw / m) sum_l D1 / D0
      hess   += (Dw / m) sum_l (D1 D1^T / D0^2 - D2 / D0)
  Breslow:                          the same with one term phi = 0 weighted Dw.
LEFT TRUNCATION. The rows are also ordered by stratum, then ENTRY descending, then row index (the E-order, once per
fit); the risk terms are copied into that order and scanned, and the tie group at time t subtracts the scanned sums
of its stratum's rows whose entry is >= t (found once per fit by a binary search, `cox_entry_bound_body`).
THE PENALTY (lifelines' elastic net on the standardized beta, `penalizer` c_k per coefficient, n the number of
subjects; lifelines 0.30.3 fitters/coxph_fitter.py:1474-1476):
  P(beta) = n sum_k c_k ((1 - l1_ratio) beta_k^2 / 2 + l1_ratio softabs(beta_k, a_i)),
  softabs(x, a) = (log(1 + e^(-a x)) + log(1 + e^(a x))) / a, a_i = 1.3^i at iteration i,
subtracted from the log-likelihood with its gradient and (diagonal) Hessian.

NEWTON-RAPHSON (lifelines `_newton_rhaphson_for_efron_model` and `utils.StepSizer`, rules stated as built for the
orchestrator's reference run). beta starts at `initial_point` (zero); each iteration adds step_size * delta of the
previous one, evaluates loglik, grad, hess, and solves -hess delta = grad (float64 Cholesky of the p x p matrix on the
host: the documented final step of an iteration, never over data). It stops when |delta| < precision, or the relative
log-likelihood change |ll - ll_prev| / -ll_prev < r_precision, or the Newton decrement grad . delta / 2 < precision
(converged), or at max_steps, a step size <= 1e-5, or |ll| < 1e-4 with |delta| > 1 (not converged; lifelines 0.30.3
coxph_fitter.py:1576-1594). THE STEP SIZER: after each iteration the norm
|delta| is recorded; when a previous large step set `temper`, the step grows back by 1.3 up to the initial step;
|delta| >= 15 multiplies it by 0.1, 5 < |delta| < 15 by 0.25 (both set `temper`); with three or more norms recorded,
the step is multiplied by 0.98 when the last three are not strictly decreasing and grown by 1.3 (at most 1) when they
are.

ONE BODY PER STEP, TWO COLUMNS. Every n-sized step is a body over binary64 words (survival/w64.mojo) below, run per
row block on the host cores by the functions of this file and one row (or one group) per device thread by
survival/survival_device.mojo; every fold is in the fixed order of survival/scan.mojo. So the host and the device
compute the same words: float64 everywhere (the Apple device through the soft binary64 arithmetic), no float32 step
anywhere, so the standard errors keep float64 accuracy against lifelines. Everything that does not change across
iterations (the orders, the groups, the standardized sorted covariates, the entry bounds, the work matrices) is built
once per fit, before the Newton loop. MEMORY: the work matrix holds n x (2m + p + 2) words, m = 1 + p + p(p + 1) / 2
(p = 10: 154 words a row; p = 50: 2,704), plus n x m with left truncation. No module state.
"""
from std.math import sqrt
from std.sys import is_defined
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from survival.common import F64P, I32P, WP, mul, logd, expd, tasks_for, sort_ids
from cholesky.chol_cell import chol_factor64, chol_solve64  # lane w886: the one small float64 Cholesky
from core.tails64 import softplus64, tanh64
from survival.scan import (
    I8P, seg_scan_words, fixed_column_sums, flag_starts32, HostScanScratch, seg_scan_words_in, fixed_column_sums_in,
    chunk_count,
)
from survival.w64 import (
    WP64, IP32, BP8, W_ZERO, W_ONE, W_TWO, W_HALF, W_INF, wadd, wsub, wmul, wdiv, wneg, wexp, wlog, wsqrt, wlt, wle,
    wgt, weq, wint, wp, ip, bp, w_last_at_or_before,
)

comptime COX_EFRON = 0
comptime COX_BRESLOW = 1

#: the read kinds of a prediction (bindings/survival_cox_door.mojo; bindings/mojolearn/_survival_cox.py)
comptime COX_PARTIAL_HAZARD = 0
comptime COX_LOG_PARTIAL_HAZARD = 1
comptime COX_CUMULATIVE_HAZARD = 2
comptime COX_SURVIVAL_FUNCTION = 3
comptime COX_MEDIAN = 4
comptime COX_PERCENTILE = 5
comptime COX_EXPECTATION = 6

#: CoxPHFitter.compute_residuals' kinds (task T17; lifelines' names, the spellings of core/schema/survival.json)
comptime COX_RESID_MARTINGALE = 0
comptime COX_RESID_DEVIANCE = 1
comptime COX_RESID_SCORE = 2
comptime COX_RESID_SCHOENFELD = 3
comptime COX_RESID_SCALED_SCHOENFELD = 4
comptime COX_RESID_DELTA_BETA = 5
#: the columns of a martingale or deviance table (lifelines' DataFrame: the duration, the event, the residual)
comptime COX_RESID_TABLE_COLUMNS = 3


@always_inline
def tri_count(p: Int) -> Int:
    return p * (p + 1) // 2


@always_inline
def tri_index(p: Int, k: Int, l: Int) -> Int:
    """The packed index of (k, l), k <= l, row-major upper triangle."""
    return k * p - k * (k - 1) // 2 + (l - k)


@always_inline
def cox_m(p: Int) -> Int:
    """Risk words of a row: R0, R1 (p), R2 (packed p(p+1)/2)."""
    return 1 + p + tri_count(p)


@always_inline
def cox_width(p: Int) -> Int:
    """Words of a work row: the m risk words, the m event words, w e x (p), w e, w e eta."""
    return 2 * cox_m(p) + p + 2


# ================================================================ the bodies (host and device columns)


@always_inline
def cox_square_body(i: Int, x: WP64, mean: WP64, dev: WP64, p: Int):
    """dev[i, j] = (x[i, j] - mean[j])^2 (the moments' second pass)."""
    for j in range(p):  # covariates
        var d = wsub(x[unsafe_offset=i * p + j], mean[unsafe_offset=j])
        dev[unsafe_offset=i * p + j] = wmul(d, d)


@always_inline
def cox_mean_body(j: Int, sums: WP64, n: Int):
    """sums[j] <- sums[j] / n, in place."""
    sums[unsafe_offset=j] = wdiv(sums[unsafe_offset=j], wint(n))


@always_inline
def cox_std_body(j: Int, sums: WP64, n: Int):
    """sums[j] <- sqrt(sums[j] / (n - 1)) (ddof 1, as pandas), 0 for one row."""
    sums[unsafe_offset=j] = wsqrt(wdiv(sums[unsafe_offset=j], wint(n - 1))) if n > 1 else W_ZERO


@always_inline
def cox_gather_body(r: Int, order: IP32, x: WP64, t: WP64, e: WP64, w: WP64, codes: IP32, has_strata: Bool,
                    ent: WP64, has_entry: Bool, mean: WP64, std: WP64, p: Int, xs: WP64, ts: WP64, es: WP64,
                    ws: WP64, st: IP32, ens: WP64):
    """Sorted position r: its standardized covariates and its time, event, weight, stratum (and entry)."""
    var i = Int(order[unsafe_offset=r])
    for j in range(p):  # covariates
        xs[unsafe_offset=r * p + j] = wdiv(wsub(x[unsafe_offset=i * p + j], mean[unsafe_offset=j]), std[unsafe_offset=j])
    ts[unsafe_offset=r] = t[unsafe_offset=i]
    es[unsafe_offset=r] = e[unsafe_offset=i]
    ws[unsafe_offset=r] = w[unsafe_offset=i]
    st[unsafe_offset=r] = codes[unsafe_offset=i] if has_strata else Int32(0)
    if has_entry:
        ens[unsafe_offset=r] = ent[unsafe_offset=i]


@always_inline
def cox_flags_body(r: Int, ts: WP64, st: IP32, gstart: BP8, sstart: BP8):
    """Whether sorted position r starts a stratum and whether it starts a tie group."""
    var new_stratum = r == 0 or st[unsafe_offset=r] != st[unsafe_offset=r - 1]
    sstart[unsafe_offset=r] = Int8(1) if new_stratum else Int8(0)
    gstart[unsafe_offset=r] = Int8(1) if (new_stratum or not weq(ts[unsafe_offset=r], ts[unsafe_offset=r - 1])) else Int8(0)


@always_inline
def cox_inverse_body(r: Int, order: IP32, inv: IP32):
    """inv[order[r]] = r: the sorted position of every caller row."""
    inv[unsafe_offset=Int(order[unsafe_offset=r])] = Int32(r)


@always_inline
def cox_entry_place_body(q: Int, eorder: IP32, inv: IP32, ent: WP64, epos: IP32, een: WP64):
    """E-order position q: the sorted (A-order) position of its row and its entry time."""
    var i = Int(eorder[unsafe_offset=q])
    epos[unsafe_offset=q] = inv[unsafe_offset=i]
    een[unsafe_offset=q] = ent[unsafe_offset=i]


@always_inline
def cox_entry_bound_body(g: Int, groups: IP32, ts: WP64, st: IP32, een: WP64, sb: IP32, bq: IP32):
    """The last E-order position of group g's stratum whose entry is >= the group's time, or -1 (a binary search over
    the stratum's entries, descending)."""
    var last = Int(groups[unsafe_offset=g + 1]) - 1
    var tg = ts[unsafe_offset=last]
    var s = Int(st[unsafe_offset=last])
    var lo = Int(sb[unsafe_offset=s])
    var hi = Int(sb[unsafe_offset=s + 1])
    var a = lo
    var b = hi
    while a < b:  # small-loop(log2 stratum size: a binary search)
        var mid = (a + b) // 2
        if wle(tg, een[unsafe_offset=mid]):
            a = mid + 1
        else:
            b = mid
    bq[unsafe_offset=g] = Int32(a - 1) if a > lo else Int32(-1)


@always_inline
def cox_eta_word(r: Int, xs: WP64, beta: WP64, p: Int) -> UInt64:
    """Sorted position r's linear predictor eta = x_std . beta, the products summed over the covariates ascending
    from +0.0: the one body of the step's terms, the fitted risk terms and the residuals' partial hazard."""
    var s = W_ZERO
    for j in range(p):  # covariates, ascending
        s = wadd(s, wmul(xs[unsafe_offset=r * p + j], beta[unsafe_offset=j]))
    return s


@always_inline
def cox_terms_body(r: Int, xs: WP64, beta: WP64, ws: WP64, es: WP64, eta: WP64, a: WP64, p: Int, m: Int,
                   width: Int):
    """Sorted position r: eta = x_std . beta (ascending covariates) and the row's work words."""
    var s = cox_eta_word(r, xs, beta, p)
    eta[unsafe_offset=r] = s
    var row = a.unsafe_offset(r * width)
    var ew = wmul(ws[unsafe_offset=r], wexp(s))
    var ev = es[unsafe_offset=r]
    var we = wmul(ws[unsafe_offset=r], ev)
    row[unsafe_offset=0] = ew
    row[unsafe_offset=m] = wmul(ew, ev)
    var at = 1 + p
    for k in range(p):  # covariates
        var ak = wmul(ew, xs[unsafe_offset=r * p + k])
        row[unsafe_offset=1 + k] = ak
        row[unsafe_offset=m + 1 + k] = wmul(ak, ev)
        row[unsafe_offset=2 * m + k] = wmul(we, xs[unsafe_offset=r * p + k])
        for l in range(k, p):  # the packed upper triangle
            var b = wmul(ak, xs[unsafe_offset=r * p + l])
            row[unsafe_offset=at] = b
            row[unsafe_offset=m + at] = wmul(b, ev)
            at += 1
    row[unsafe_offset=2 * m + p] = we
    row[unsafe_offset=2 * m + p + 1] = wmul(we, s)


@always_inline
def cox_entry_copy_body(q: Int, epos: IP32, a: WP64, width: Int, ea: WP64, ecols: Int):
    """E-order row q: the first `ecols` words of its sorted row (its risk terms)."""
    var src = a.unsafe_offset(Int(epos[unsafe_offset=q]) * width)
    var dst = ea.unsafe_offset(q * ecols)
    for c in range(ecols):  # the risk words
        dst[unsafe_offset=c] = src[unsafe_offset=c]


@always_inline
def _risk[ENTRY: Bool](row: WP64, erow: WP64, has: Bool, c: Int) -> UInt64:
    """Risk word c of a group: the scanned sum, less the late entrants' scanned sum with left truncation."""
    comptime if ENTRY:
        if has:
            return wsub(row[unsafe_offset=c], erow[unsafe_offset=c])
    return row[unsafe_offset=c]


@always_inline
@always_inline
def cox_group_count_body(g: Int, groups: IP32, es: WP64, gcount: IP32):
    """Tie group g's event count (exact; once per fit: it does not change across the iterations)."""
    var count = 0
    for r in range(Int(groups[unsafe_offset=g]), Int(groups[unsafe_offset=g + 1])):  # the group's rows
        if not weq(es[unsafe_offset=r], W_ZERO):
            count += 1
    gcount[unsafe_offset=g] = Int32(count)


@always_inline
def cox_group_body[ENTRY: Bool](g: Int, groups: IP32, gcount: IP32, a: WP64, ea: WP64, bq: IP32, qp: WP64,
                                width: Int, m: Int, p: Int, ties: Int):
    """Tie group g's m output words (loglik, grad, packed Hessian) from its last row's scanned sums."""
    var q = qp.unsafe_offset(g * m)
    for c in range(m):  # the group's output words
        q[unsafe_offset=c] = W_ZERO
    var last = Int(groups[unsafe_offset=g + 1]) - 1
    var count = Int(gcount[unsafe_offset=g])
    if count == 0:
        return
    var row = a.unsafe_offset(last * width)
    var has = False
    var erow = ea
    comptime if ENTRY:
        var b = Int(bq[unsafe_offset=g])
        has = b >= 0
        if has:
            erow = ea.unsafe_offset(b * m)
    var dw = row[unsafe_offset=2 * m + p]
    var terms_n = count if ties == COX_EFRON else 1
    var wa = wdiv(dw, wint(terms_n))
    q[unsafe_offset=0] = row[unsafe_offset=2 * m + p + 1]
    for k in range(p):  # covariates
        q[unsafe_offset=1 + k] = row[unsafe_offset=2 * m + k]
    for l_term in range(terms_n):  # Efron's terms of the tie group (one for Breslow)
        var phi = wdiv(wint(l_term), wint(terms_n)) if ties == COX_EFRON else W_ZERO
        var d0 = wsub(_risk[ENTRY](row, erow, has, 0), wmul(phi, row[unsafe_offset=m]))
        q[unsafe_offset=0] = wsub(q[unsafe_offset=0], wmul(wa, wlog(d0)))
        var at = 1 + p
        for k in range(p):  # covariates
            var d1k = wsub(_risk[ENTRY](row, erow, has, 1 + k), wmul(phi, row[unsafe_offset=m + 1 + k]))
            var ak = wdiv(d1k, d0)
            q[unsafe_offset=1 + k] = wsub(q[unsafe_offset=1 + k], wmul(wa, ak))
            for l in range(k, p):  # the packed upper triangle
                var d1l = wsub(_risk[ENTRY](row, erow, has, 1 + l), wmul(phi, row[unsafe_offset=m + 1 + l]))
                var d2 = wsub(_risk[ENTRY](row, erow, has, at), wmul(phi, row[unsafe_offset=m + at]))
                q[unsafe_offset=at] = wadd(q[unsafe_offset=at], wmul(wa, wsub(wmul(ak, wdiv(d1l, d0)), wdiv(d2, d0))))
                at += 1


#: THE LARGE TIE GROUP (lane ref-gaps-1): a tie group with more Efron terms than this (its events) has its term sum
#: split one term per thread instead of one serial loop of count x p^2 terms on one thread. Chosen from cost, not from
#: any dataset: below it the group's serial loop is a small part of a step (the scans already cost O(n m)); above
#: it a single thread's loop is what the step waits on (1e5 tied events: 1e5 serial terms of m words). The rule is
#: tested once per fit (`cox_tie_any_body`, the largest count); a fit without such a group runs the per-group body
#: unchanged.
comptime COX_TIE_SPLIT = 256


@always_inline
def cox_tie_any_body(g: Int, gcount: IP32, flag: IP32):
    """Group g sets the fit's flag word when its event count exceeds COX_TIE_SPLIT (every writer writes 1)."""
    if Int(gcount[unsafe_offset=g]) > COX_TIE_SPLIT:
        flag[unsafe_offset=0] = Int32(1)


@always_inline
def cox_tie_term_body[ENTRY: Bool](r: Int, gop: IP32, groups: IP32, gcount: IP32, a: WP64, ea: WP64, bq: IP32,
                                   tp: WP64, width: Int, m: Int, p: Int):
    """Sorted position r of a LARGE tie group (more than COX_TIE_SPLIT events): when r is the group's l-th row and
    l < its event count, the l-th Efron term's m words (phi = l / count, D. = R. - phi G.: Dw/count log D0,
    Dw/count D1/D0 and Dw/count (D1 D1^T / D0^2 - D2 / D0), the summands of `cox_group_body`'s loop) into row r of
    `tp`. Every other row of `tp` is never written (zero, allocated so once per fit), so the segmented scan of `tp`
    over the groups (survival/scan.mojo's fixed order) ends each large group's rows with its term sums."""
    var g = Int(gop[unsafe_offset=r])
    var count = Int(gcount[unsafe_offset=g])
    if count <= COX_TIE_SPLIT:
        return
    var first = Int(groups[unsafe_offset=g])
    var l_term = r - first
    if l_term >= count:
        return
    var last = Int(groups[unsafe_offset=g + 1]) - 1
    var row = a.unsafe_offset(last * width)
    var has = False
    var erow = ea
    comptime if ENTRY:
        var b = Int(bq[unsafe_offset=g])
        has = b >= 0
        if has:
            erow = ea.unsafe_offset(b * m)
    var wa = wdiv(row[unsafe_offset=2 * m + p], wint(count))
    var phi = wdiv(wint(l_term), wint(count))
    var t = tp.unsafe_offset(r * m)
    var d0 = wsub(_risk[ENTRY](row, erow, has, 0), wmul(phi, row[unsafe_offset=m]))
    t[unsafe_offset=0] = wmul(wa, wlog(d0))
    var at = 1 + p
    for k in range(p):  # covariates
        var d1k = wsub(_risk[ENTRY](row, erow, has, 1 + k), wmul(phi, row[unsafe_offset=m + 1 + k]))
        var ak = wdiv(d1k, d0)
        t[unsafe_offset=1 + k] = wmul(wa, ak)
        for l in range(k, p):  # the packed upper triangle
            var d1l = wsub(_risk[ENTRY](row, erow, has, 1 + l), wmul(phi, row[unsafe_offset=m + 1 + l]))
            var d2 = wsub(_risk[ENTRY](row, erow, has, at), wmul(phi, row[unsafe_offset=m + at]))
            t[unsafe_offset=at] = wmul(wa, wsub(wmul(ak, wdiv(d1l, d0)), wdiv(d2, d0)))
            at += 1


@always_inline
def cox_group_split_body[ENTRY: Bool](g: Int, groups: IP32, gcount: IP32, a: WP64, ea: WP64, bq: IP32, qp: WP64,
                                      tsum: WP64, width: Int, m: Int, p: Int, ties: Int):
    """`cox_group_body` of a fit that holds a large tie group (Efron, chosen once per fit): a group of at most
    COX_TIE_SPLIT events runs `cox_group_body` itself (the same words); a larger one takes its Efron sums from the
    scanned term rows `tsum` at its last row (`cox_tie_term_body`) instead of its serial loop. Bits change for the
    large groups only (their term sum folds in the scan's fixed order, the same on every column)."""
    var count = Int(gcount[unsafe_offset=g])
    if count <= COX_TIE_SPLIT or ties != COX_EFRON:
        cox_group_body[ENTRY](g, groups, gcount, a, ea, bq, qp, width, m, p, ties)
        return
    var q = qp.unsafe_offset(g * m)
    var last = Int(groups[unsafe_offset=g + 1]) - 1
    var row = a.unsafe_offset(last * width)
    var s = tsum.unsafe_offset(last * m)
    q[unsafe_offset=0] = wsub(row[unsafe_offset=2 * m + p + 1], s[unsafe_offset=0])
    for k in range(p):  # covariates
        q[unsafe_offset=1 + k] = wsub(row[unsafe_offset=2 * m + k], s[unsafe_offset=1 + k])
    for c in range(1 + p, m):  # the packed Hessian words
        q[unsafe_offset=c] = s[unsafe_offset=c]


@always_inline
def cox_risk_terms_body(r: Int, xs: WP64, beta: WP64, ws: WP64, es: WP64, eta: WP64, a: WP64, p: Int):
    """Sorted position r at the fitted beta: eta and the row's risk words w e^eta, w e^eta x and its w e."""
    var s = cox_eta_word(r, xs, beta, p)
    eta[unsafe_offset=r] = s
    var width = 2 + p
    var ew = wmul(ws[unsafe_offset=r], wexp(s))
    a[unsafe_offset=r * width] = ew
    for k in range(p):  # covariates
        a[unsafe_offset=r * width + 1 + k] = wmul(ew, xs[unsafe_offset=r * p + k])
    a[unsafe_offset=r * width + 1 + p] = wmul(ws[unsafe_offset=r], es[unsafe_offset=r])


@always_inline
def cox_risk_take_body[ENTRY: Bool](g: Int, groups: IP32, a: WP64, ea: WP64, bq: IP32, st: IP32, ts: WP64, p: Int,
                                    ost: IP32, otime: WP64, odw: WP64, or0: WP64, or1: WP64):
    """Tie group g of the fitted model: its stratum, time, weighted events and risk sums R0, R1."""
    var width = 2 + p
    var last = Int(groups[unsafe_offset=g + 1]) - 1
    var row = a.unsafe_offset(last * width)
    var has = False
    var erow = ea
    comptime if ENTRY:
        var b = Int(bq[unsafe_offset=g])
        has = b >= 0
        if has:
            erow = ea.unsafe_offset(b * (1 + p))
    ost[unsafe_offset=g] = st[unsafe_offset=last]
    otime[unsafe_offset=g] = ts[unsafe_offset=last]
    odw[unsafe_offset=g] = row[unsafe_offset=1 + p]
    or0[unsafe_offset=g] = _risk[ENTRY](row, erow, has, 0)
    for k in range(p):  # covariates
        or1[unsafe_offset=g * p + k] = _risk[ENTRY](row, erow, has, 1 + k)


@always_inline
def cox_resid_fill_body(gg: Int, g_count: Int, p: Int, rp: WP64, fp: BP8, osp: IP32, odp: WP64, o0: WP64,
                        o1: WP64):
    """Reversed group position gg (time ascending within each stratum): Dw / R0 and Dw R1 / R0^2, and whether it
    starts a stratum (the earliest group of its stratum)."""
    var width = 1 + p
    var g = g_count - 1 - gg
    var h = wdiv(odp[unsafe_offset=g], o0[unsafe_offset=g])
    rp[unsafe_offset=gg * width] = h
    for k in range(p):  # covariates
        rp[unsafe_offset=gg * width + 1 + k] = wmul(h, wdiv(o1[unsafe_offset=g * p + k], o0[unsafe_offset=g]))
    fp[unsafe_offset=gg] = Int8(1) if (g == g_count - 1 or osp[unsafe_offset=g + 1] != osp[unsafe_offset=g]) else Int8(0)


@always_inline
def cox_entry_c_body(r: Int, st: IP32, sb: IP32, gop: IP32, gtime: WP64, ens: WP64, g_count: Int, ce: IP32):
    """With left truncation: the reversed position of the latest event group of row r's stratum at or before its
    entry, or -1 (a binary search over the stratum's groups, time descending)."""
    var s = Int(st[unsafe_offset=r])
    var gfirst = Int(gop[unsafe_offset=Int(sb[unsafe_offset=s])])
    var glast = Int(gop[unsafe_offset=Int(sb[unsafe_offset=s + 1]) - 1])
    var lo = gfirst
    var hi = glast + 1
    while lo < hi:  # small-loop(log2 groups: a binary search)
        var mid = (lo + hi) // 2
        if wle(gtime[unsafe_offset=mid], ens[unsafe_offset=r]):
            hi = mid
        else:
            lo = mid + 1
    ce[unsafe_offset=r] = Int32(g_count - 1 - lo) if lo <= glast else Int32(-1)


@always_inline
def cox_resid_body[ENTRY: Bool](r: Int, order: IP32, gop: IP32, xs: WP64, es: WP64, ws: WP64, eta: WP64, rp: WP64,
                                o0: WP64, o1: WP64, ce: IP32, resp: WP64, g_count: Int, p: Int):
    """Sorted position r: its weighted score residual w_i r_i (Breslow form, module docstring of the door) into the
    caller's row order."""
    var width = 1 + p
    var g = Int(gop[unsafe_offset=r])
    var gg = g_count - 1 - g
    var c0 = rp[unsafe_offset=gg * width]
    var cb = -1
    comptime if ENTRY:
        cb = Int(ce[unsafe_offset=r])
        if cb >= 0:
            c0 = wsub(c0, rp[unsafe_offset=cb * width])
    var ex = wexp(eta[unsafe_offset=r])
    var i = Int(order[unsafe_offset=r])
    var event = not weq(es[unsafe_offset=r], W_ZERO)
    for k in range(p):  # covariates
        var x = xs[unsafe_offset=r * p + k]
        var ck = rp[unsafe_offset=gg * width + 1 + k]
        comptime if ENTRY:
            if cb >= 0:
                ck = wsub(ck, rp[unsafe_offset=cb * width + 1 + k])
        var v = wneg(wmul(ex, wsub(wmul(x, c0), ck)))
        if event:
            v = wadd(v, wsub(x, wdiv(o1[unsafe_offset=g * p + k], o0[unsafe_offset=g])))
        resp[unsafe_offset=i * p + k] = wmul(ws[unsafe_offset=r], v)


# THE ROW FORM OF THE SCORE RESIDUALS (lane SFIX2, 2026-12-06): lifelines 0.30.3 coxph_fitter.py
# `_compute_score_within_strata` (its own comment: "doesn't handle ties"), which every robust or clustered CoxPHFitter
# fit without entry times feeds to its sandwich. The rows are in lifelines' order L, `_preprocess_dataframe`'s
# sort_values by (strata, duration, event) with the row index breaking ties (a multi-key sort is stable); each row q
# of L has the risk set "rows q .. end of its stratum in L" (a reverse cumulative sum by row, not by tie group), and
# its residual sums the event terms of the rows 0 .. q of its stratum in L:
#   r_q = -phi_q sum_{j <= q, E_j} (w_j / R_j) (x_q - S1_j / R_j) + E_q (x_q - S1_q / R_q),  R_q = sum_{k >= q} w phi,
# then times w_q. Before, the tie-grouped Breslow form (the bodies above) was used, which lifelines does not compute:
# with tied durations the sandwich was 0.67 to 0.72 of lifelines' (the CoxPHFitter.oracle cases robust and cluster,
# standard errors 0.1306 for 0.1562), in the native oracle check and through C alike. Positions are sorted positions
# r of the fit (CoxData's arrays); `lpos[q]` is the r of L's q-th row. Fits with entry times keep the tie-grouped form
# above (its at-risk interval (entry, t]); lifelines' CoxPHFitter ignores entry in its residuals (open doubt, RESULT).


@always_inline
def cox_lrow_fill_body(u: Int, n: Int, p: Int, lpos: IP32, st: IP32, xs: WP64, ws: WP64, eta: WP64, a: WP64,
                       fl: BP8):
    """Reversed L position u (the row q = n - 1 - u): [w phi, x_k w phi] (lifelines' `weights * phi_s` and
    `X * (weights * phi_s)`), and whether u starts a stratum in the reversed order (its forward segmented scan is
    L's reverse cumulative sum)."""
    var width = 1 + p
    var q = n - 1 - u
    var r = Int(lpos[unsafe_offset=q])
    var wphi = wmul(ws[unsafe_offset=r], wexp(eta[unsafe_offset=r]))
    a[unsafe_offset=u * width] = wphi
    for k in range(p):  # covariates
        a[unsafe_offset=u * width + 1 + k] = wmul(xs[unsafe_offset=r * p + k], wphi)
    fl[unsafe_offset=u] = Int8(1) if (u == 0 or st[unsafe_offset=Int(lpos[unsafe_offset=q + 1])] != st[unsafe_offset=r]) else Int8(0)


@always_inline
def cox_lrow_hazard_body(q: Int, n: Int, p: Int, lpos: IP32, st: IP32, es: WP64, ws: WP64, a: WP64, b: WP64,
                         fl: BP8):
    """L position q: h = E w / R and h S1_k / R (zero for a censoring), and whether q starts a stratum in L (their
    forward segmented scan is the sum over j <= q)."""
    var width = 1 + p
    var r = Int(lpos[unsafe_offset=q])
    var u = n - 1 - q
    var rsum = a[unsafe_offset=u * width]
    var h = W_ZERO
    if not weq(es[unsafe_offset=r], W_ZERO):
        h = wdiv(ws[unsafe_offset=r], rsum)
    b[unsafe_offset=q * width] = h
    for k in range(p):  # covariates
        b[unsafe_offset=q * width + 1 + k] = wmul(h, wdiv(a[unsafe_offset=u * width + 1 + k], rsum))
    fl[unsafe_offset=q] = Int8(1) if (q == 0 or st[unsafe_offset=Int(lpos[unsafe_offset=q - 1])] != st[unsafe_offset=r]) else Int8(0)


@always_inline
def cox_lrow_resid_body(q: Int, n: Int, p: Int, lpos: IP32, order: IP32, xs: WP64, es: WP64, ws: WP64, eta: WP64,
                        a: WP64, b: WP64, resp: WP64):
    """L position q: its weighted score residual (the row form above) into the caller's row order."""
    var width = 1 + p
    var r = Int(lpos[unsafe_offset=q])
    var u = n - 1 - q
    var phi = wexp(eta[unsafe_offset=r])
    var c0 = b[unsafe_offset=q * width]
    var rsum = a[unsafe_offset=u * width]
    var event = not weq(es[unsafe_offset=r], W_ZERO)
    var i = Int(order[unsafe_offset=r])
    for k in range(p):  # covariates
        var x = xs[unsafe_offset=r * p + k]
        var v = wneg(wmul(phi, wsub(wmul(x, c0), b[unsafe_offset=q * width + 1 + k])))
        if event:
            v = wadd(v, wsub(x, wdiv(a[unsafe_offset=u * width + 1 + k], rsum)))
        resp[unsafe_offset=i * p + k] = wmul(ws[unsafe_offset=r], v)


@always_inline
def cox_inverse_order_body(r: Int, order: IP32, inv: WP):
    """inv[order[r]] = r: the sorted position of every caller row."""
    inv[unsafe_offset=Int(order[unsafe_offset=r])] = r


@always_inline
def cox_event_key_body(r: Int, es: WP64, dst: WP64):
    """The event flag of sorted position r as a sort key: 1.0 for an event, 0.0 for a censoring (lifelines sorts
    censorings first at a tied duration)."""
    dst[unsafe_offset=r] = W_ONE if not weq(es[unsafe_offset=r], W_ZERO) else W_ZERO


@always_inline
def cox_cluster_gather_body(q: Int, corder: IP32, cluster: IP32, res: WP64, p: Int, cres: WP64, cflags: BP8):
    """Cluster-order position q: its row's residuals and whether it starts a cluster."""
    var i = Int(corder[unsafe_offset=q])
    for k in range(p):  # covariates
        cres[unsafe_offset=q * p + k] = res[unsafe_offset=i * p + k]
    cflags[unsafe_offset=q] = Int8(1) if (q == 0 or cluster[unsafe_offset=i] != cluster[unsafe_offset=Int(corder[unsafe_offset=q - 1])]) else Int8(0)


@always_inline
def cox_cluster_take_body(c: Int, cb: IP32, cres: WP64, p: Int, dst: WP64):
    """Cluster c's residual sum: the scanned value at its last row."""
    var last = Int(cb[unsafe_offset=c + 1]) - 1
    for k in range(p):  # covariates
        dst[unsafe_offset=c * p + k] = cres[unsafe_offset=last * p + k]


@always_inline
def cox_row_times_body(i: Int, rr: WP64, v: WP64, dv: WP64, p: Int):
    """Row i of R times the p x p matrix V into dv's row i, each product summed over q ascending from +0.0: the
    sandwich's (R V) and CoxPHFitter's delta_beta residuals (the score residuals times the scaled variance)."""
    for k in range(p):  # (R V) row i
        var s = W_ZERO
        for q in range(p):
            s = wadd(s, wmul(rr[unsafe_offset=i * p + q], v[unsafe_offset=q * p + k]))
        dv[unsafe_offset=i * p + k] = s


@always_inline
def cox_outer_body(i: Int, rr: WP64, v: WP64, dv: WP64, dst: WP64, p: Int):
    """Row i of the sandwich: (R V) row i, ascending, then its packed outer product."""
    cox_row_times_body(i, rr, v, dv, p)
    var tc = tri_count(p)
    var at = 0
    for k in range(p):  # the packed upper triangle of the outer product
        for l in range(k, p):
            dst[unsafe_offset=i * tc + at] = wmul(dv[unsafe_offset=i * p + k], dv[unsafe_offset=i * p + l])
            at += 1


# CoxPHFitter.compute_residuals (task T17; lifelines 0.27 coxph_fitter.py `_compute_martingale`, `_compute_deviance`,
# `_compute_score`, `_compute_schoenfeld`, `_compute_scaled_schoenfeld`, `_compute_delta_beta`). Every kind reads the
# fit's own words: the partial hazard is `cox_eta_word` at beta = params * std (the fit's standardized rows), the
# baseline the fitted baseline_cumulative_hazard_, the score residuals `cox_score_residuals` (the robust variance's
# body), the Schoenfeld residuals survival/cox_tv_diag.mojo `cox_schoenfeld_on` (the fit's step words), delta_beta
# `cox_row_times_body`. A kind fills a table in the caller's row order; `cox_resid_take_body` lays it out in lifelines'
# row order L (`cox_lifelines_order`: stratum, duration, censorings first, row index), the event rows only for the
# Schoenfeld kinds, with each output row's caller index.


def cox_scaled_variance(variance: F64P, std: F64P, p: Int) -> List[Float64]:
    """lifelines' `_compute_delta_beta` scaled variance V * tile(norm_std, (p, 1)).T: entry (a, c) is V[a, c] std[a]
    (p x p, once per call on the host for both columns: the delta_beta residuals are the score residuals times it)."""
    var sv = List[Float64](length=max(p * p, 1), fill=0.0)
    for a in range(p):  # small-loop(p x p: the scaled variance)
        for c in range(p):
            sv[a * p + c] = mul(variance[unsafe_offset=a * p + c], std[unsafe_offset=a])
    return sv^


@always_inline
def cox_base_at(base_t: WP64, nb: Int, cum: WP64, k: Int, s: Int, t: UInt64) -> UInt64:
    """The fitted baseline cumulative hazard of stratum s (k columns) at time t as a right-continuous step: its value
    at the last baseline time at or before t, 0 before the first (at a training duration: that duration's own row,
    lifelines' `baseline_cumulative_hazard_.loc[T]`)."""
    var u = w_last_at_or_before(base_t, nb, t)
    if u < 0:
        return W_ZERO
    return cum[unsafe_offset=u * k + s]


@always_inline
def cox_martingale_body[DEVIANCE: Bool, ENTRY: Bool](r: Int, order: IP32, xs: WP64, beta: WP64, p: Int, ts: WP64,
                                                   es: WP64, st: IP32, ens: WP64, base_t: WP64, nb: Int, cum: WP64,
                                                   k: Int, dst: WP64):
    """Sorted position r: the martingale residual m = e - H0_s(t) exp(eta) (lifelines' `_compute_martingale`; with
    entry times the counting-process form e - (H0_s(t) - H0_s(entry)) exp(eta), the subject at risk on (entry, t]),
    or with DEVIANCE its deviance residual sign(m) sqrt(-2 (m + e log(e - m))), the log term 0 where e - m <= 0
    (`_compute_deviance`); with the duration and the event, as lifelines' table, into row order[r] of the caller-order
    table (COX_RESID_TABLE_COLUMNS words a row). Unweighted, as lifelines."""
    var s = Int(st[unsafe_offset=r])
    var h = cox_base_at(base_t, nb, cum, k, s, ts[unsafe_offset=r])
    comptime if ENTRY:
        h = wsub(h, cox_base_at(base_t, nb, cum, k, s, ens[unsafe_offset=r]))
    var e = es[unsafe_offset=r]
    var m = wsub(e, wmul(h, wexp(cox_eta_word(r, xs, beta, p))))
    var v = m
    comptime if DEVIANCE:
        var lt = W_ZERO
        var em = wsub(e, m)
        if wgt(em, W_ZERO):
            lt = wmul(e, wlog(em))
        var root = wsqrt(wneg(wmul(W_TWO, wadd(m, lt))))
        if wgt(m, W_ZERO):
            v = root
        elif wlt(m, W_ZERO):
            v = wneg(root)
        else:
            v = W_ZERO
    var i = Int(order[unsafe_offset=r])
    dst[unsafe_offset=i * COX_RESID_TABLE_COLUMNS] = ts[unsafe_offset=r]
    dst[unsafe_offset=i * COX_RESID_TABLE_COLUMNS + 1] = e
    dst[unsafe_offset=i * COX_RESID_TABLE_COLUMNS + 2] = v


@always_inline
def cox_sch_scatter_body(q: Int, n: Int, p: Int, picked: IP32, order: IP32, src: WP64, dst: WP64):
    """Event q of the Schoenfeld pass (time ascending: its sorted position n - 1 - picked[q], survival/cox_tv_diag.mojo
    `schoenfeld_resid_body`'s): its p words into its caller row of the caller-order table."""
    var i = Int(order[unsafe_offset=n - 1 - Int(picked[unsafe_offset=q])])
    for j in range(p):  # covariates
        dst[unsafe_offset=i * p + j] = src[unsafe_offset=q * p + j]


@always_inline
def cox_lflag_body(q: Int, lpos: IP32, es: WP64, flags: BP8):
    """Position q of lifelines' order L: 1 when its row is an event (a Schoenfeld kind keeps only those rows)."""
    flags[unsafe_offset=q] = Int8(0) if weq(es[unsafe_offset=Int(lpos[unsafe_offset=q])], W_ZERO) else Int8(1)


@always_inline
def cox_resid_take_body(o: Int, picked: IP32, has_pick: Bool, lpos: IP32, order: IP32, full: WP64, cols: Int,
                        dst: WP64, idx: WP64):
    """Output row o: the o-th row of lifelines' order L (with `has_pick` the o-th picked position: the event rows),
    its `cols` words copied from the caller-order table, and its caller row index (lifelines' index) as a word."""
    var q = Int(picked[unsafe_offset=o]) if has_pick else o
    var i = Int(order[unsafe_offset=Int(lpos[unsafe_offset=q])])
    idx[unsafe_offset=o] = wint(i)
    for j in range(cols):  # the row's columns
        dst[unsafe_offset=o * cols + j] = full[unsafe_offset=i * cols + j]


@always_inline
def cox_cells_body(g: Int, gs: IP32, gt: WP64, gd: WP64, g0: WP64, times: WP64, u_count: Int, k: Int, hazard: WP64):
    """The Breslow hazard Dw / R0 of tie group g at its (time, stratum) cell (one cell per group)."""
    var u = w_last_at_or_before(times, u_count, gt[unsafe_offset=g])
    hazard[unsafe_offset=u * k + Int(gs[unsafe_offset=g])] = wdiv(gd[unsafe_offset=g], g0[unsafe_offset=g])


@always_inline
def cox_exp_neg_body(c: Int, cum: WP64, surv: WP64):
    surv[unsafe_offset=c] = wexp(wneg(cum[unsafe_offset=c]))


@always_inline
def cox_eta_back_body(r: Int, order: IP32, eta: WP64, dst: WP64):
    dst[unsafe_offset=Int(order[unsafe_offset=r])] = eta[unsafe_offset=r]


@always_inline
def cox_predict_at_body(c: Int, times: WP64, base_t: WP64, nb: Int, at_idx: IP32):
    """Evaluation time c's baseline row: the last baseline time at or before `times[c]`, or -1. Computed once per
    time per prediction call and shared by every row (`cox_predict_body`)."""
    at_idx[unsafe_offset=c] = Int32(w_last_at_or_before(base_t, nb, times[unsafe_offset=c]))


@always_inline
def cox_predict_body(i: Int, kind: Int, q: UInt64, x: WP64, params: WP64, mean: WP64, times: WP64, nt: Int,
                     at_idx: IP32, base_t: WP64, nb: Int, strata: IP32, k: Int, cum: WP64, dst: WP64, m: Int,
                     p: Int):
    """Row i of a prediction of kind `kind` (COX_*): its log partial hazard, partial hazard, or its curve read at
    `times` (cumulative hazard, survival, the first time with survival <= q, or the trapezoid area). `at_idx[c]` is
    time c's baseline row (`cox_predict_at_body`)."""
    # perf-audit-12: the baseline binary search depends on the time only; it was repeated for every row (m x nt
    # searches per call). It is now done once per time by `cox_predict_at_body`; same index, same words.
    var eta = W_ZERO
    for j in range(p):  # covariates, ascending
        eta = wadd(eta, wmul(wsub(x[unsafe_offset=i * p + j], mean[unsafe_offset=j]), params[unsafe_offset=j]))
    if kind == COX_LOG_PARTIAL_HAZARD:
        dst[unsafe_offset=i] = eta
        return
    var ph = wexp(eta)
    if kind == COX_PARTIAL_HAZARD:
        dst[unsafe_offset=i] = ph
        return
    var s = Int(strata[unsafe_offset=i])
    var found = W_INF
    var area = W_ZERO
    var prev_t = W_ZERO
    var prev_s = W_ONE
    for c in range(nt):  # the evaluation times, ascending for the timeline reads
        # final-tab (lifelines 0.30.3 coxph_fitter.py:2378-2384, utils/__init__.py:1638-1640): the baseline
        # cumulative hazard is read at each time by np.interp (linear between the baseline times, clamped to the
        # first and last values outside them; numpy's slope * (x - x_j) + y_j), then times the partial hazard. On
        # the baseline grid (the default timeline_, the median, percentile and expectation reads) this is the
        # grid value itself; it was a right-continuous step read (0 before the first time) at other times.
        var tc = times[unsafe_offset=c]
        var at = Int(at_idx[unsafe_offset=c])  # w_last_at_or_before(base_t, nb, tc), once per time (`cox_predict_at_body`)
        var c0 = W_ZERO
        if nb > 0:
            if at < 0:
                c0 = cum[unsafe_offset=s]
            elif at >= nb - 1 or weq(tc, base_t[unsafe_offset=at]):
                c0 = cum[unsafe_offset=at * k + s]
            else:
                var y0 = cum[unsafe_offset=at * k + s]
                var slope = wdiv(wsub(cum[unsafe_offset=(at + 1) * k + s], y0), wsub(base_t[unsafe_offset=at + 1], base_t[unsafe_offset=at]))
                c0 = wadd(wmul(slope, wsub(tc, base_t[unsafe_offset=at])), y0)
        var h = wmul(c0, ph)
        var surv = wexp(wneg(h))
        if kind == COX_CUMULATIVE_HAZARD:
            dst[unsafe_offset=c * m + i] = h  # lifelines' layout: one row per time, one column per subject
        elif kind == COX_SURVIVAL_FUNCTION:
            dst[unsafe_offset=c * m + i] = surv
        elif kind == COX_MEDIAN or kind == COX_PERCENTILE:
            if wle(surv, q) and found == W_INF:
                found = times[unsafe_offset=c]
        else:
            if c > 0:
                area = wadd(area, wmul(wsub(times[unsafe_offset=c], prev_t), wmul(W_HALF, wadd(surv, prev_s))))
        prev_t = times[unsafe_offset=c]
        prev_s = surv
    if kind == COX_MEDIAN or kind == COX_PERCENTILE:
        dst[unsafe_offset=i] = found
    elif kind == COX_EXPECTATION:
        dst[unsafe_offset=i] = area


# ================================================================ the host column


@always_inline
def _wf(values: List[Float64]) -> WP64:
    return wp(Int(values.unsafe_ptr()))


@always_inline
def _wi(values: List[Int32]) -> IP32:
    return ip(Int(values.unsafe_ptr()))


@always_inline
def _wb(values: List[Int8]) -> BP8:
    return bp(Int(values.unsafe_ptr()))


struct CoxData(Movable):
    """The fit's sorted, standardized rows, its tie groups and (with left truncation) its E-order, built once per fit."""
    var n: Int
    var p: Int
    var k: Int
    var has_entry: Bool
    var order: List[Int32]
    var x: List[Float64]
    var t: List[Float64]
    var e: List[Float64]
    var w: List[Float64]
    var en: List[Float64]
    var stratum: List[Int32]
    var gstart: List[Int8]
    var sstart: List[Int8]
    var groups: List[Int32]
    var gcount: List[Int32]
    var group_of: List[Int32]
    var sb: List[Int32]
    var epos: List[Int32]
    var een: List[Float64]
    var bq: List[Int32]
    var mean: List[Float64]
    var std: List[Float64]

    def __init__(out self):
        self.n = 0
        self.p = 0
        self.k = 1
        self.has_entry = False
        self.order = List[Int32]()
        self.x = List[Float64]()
        self.t = List[Float64]()
        self.e = List[Float64]()
        self.w = List[Float64]()
        self.en = List[Float64]()
        self.stratum = List[Int32]()
        self.gstart = List[Int8]()
        self.sstart = List[Int8]()
        self.groups = List[Int32]()
        self.gcount = List[Int32]()
        self.group_of = List[Int32]()
        self.sb = List[Int32]()
        self.epos = List[Int32]()
        self.een = List[Float64]()
        self.bq = List[Int32]()
        self.mean = List[Float64]()
        self.std = List[Float64]()

    def n_groups(self) -> Int:
        return len(self.groups) - 1


def column_moments(x: F64P, n: Int, p: Int) -> Tuple[List[Float64], List[Float64]]:
    """The column means and standard deviations (ddof 1, as pandas) of the n x p matrix, in the fixed fold order."""
    var mean = List[Float64](length=p, fill=0.0)
    var std = List[Float64](length=p, fill=0.0)
    fixed_column_sums(x, n, p, F64P(unsafe_from_address=Int(mean.unsafe_ptr())))
    var mw = _wf(mean)
    for j in range(p):  # small-loop(p: covariates)
        cox_mean_body(j, mw, n)
    var dev = List[Float64](length=n * p, fill=0.0)
    var xw = wp(Int(x))
    var dw = _wf(dev)
    var units = tasks_for(n, n * p)
    var chunk = host_predict_chunk(n, units)

    def square(unit: Int) {imm xw, imm n, imm p, imm mw, imm dw, imm chunk}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            cox_square_body(i, xw, mw, dw, p)

    host_parallelize(square, units)
    fixed_column_sums(F64P(unsafe_from_address=Int(dev.unsafe_ptr())), n, p,
                      F64P(unsafe_from_address=Int(std.unsafe_ptr())))
    var sw = _wf(std)
    for j in range(p):  # small-loop(p: covariates)
        cox_std_body(j, sw, n)
    _ = len(dev)
    return (mean^, std^)


def stable_by_code(ids: List[Int], codes: I32P, k: Int) -> List[Int]:
    """`ids` reordered by codes[ids[r]] ascending, stably (a counting sort: counts per task and code, one prefix in
    (code, task) order, every task places its own rows)."""
    var n = len(ids)
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)
    var counts = List[Int](length=units * k, fill=0)
    var cp = WP(unsafe_from_address=Int(counts.unsafe_ptr()))
    var idp = WP(unsafe_from_address=Int(ids.unsafe_ptr()))

    def count(unit: Int) {imm n, imm chunk, imm cp, imm idp, imm codes, imm k}:
        for r in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's positions
            cp[unsafe_offset=unit * k + Int(codes[unsafe_offset=idp[unsafe_offset=r]])] += 1

    host_parallelize(count, units)
    var total = 0
    for c in range(k):  # small-loop(strata x tasks: the exclusive prefix in (code, task) order)
        for u in range(units):
            var v = counts[u * k + c]
            counts[u * k + c] = total
            total += v
    var out = List[Int](length=n, fill=0)
    var op = WP(unsafe_from_address=Int(out.unsafe_ptr()))

    def place(unit: Int) {imm n, imm chunk, imm cp, imm idp, imm codes, imm k, imm op}:
        for r in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's positions, in order
            var c = Int(codes[unsafe_offset=idp[unsafe_offset=r]])
            op[unsafe_offset=cp[unsafe_offset=unit * k + c]] = idp[unsafe_offset=r]
            cp[unsafe_offset=unit * k + c] += 1

    host_parallelize(place, units)
    _ = len(counts)
    _ = len(ids)
    return out^


def identity_ids(n: Int) -> List[Int]:
    """0 .. n - 1, in parallel."""
    var ids = List[Int](length=n, fill=0)
    var idp = WP(unsafe_from_address=Int(ids.unsafe_ptr()))
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)

    def fill(unit: Int) {imm idp, imm n, imm chunk}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's positions
            idp[unsafe_offset=i] = i

    host_parallelize(fill, units)
    return ids^


def narrow_ids(ids: List[Int]) -> List[Int32]:
    """A host order as Int32 words (the bodies' index form), in parallel."""
    var n = len(ids)
    var out = List[Int32](length=n, fill=Int32(0))
    var src = WP(unsafe_from_address=Int(ids.unsafe_ptr()))
    var dst = _wi(out)
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)

    def copy(unit: Int) {imm src, imm dst, imm n, imm chunk}:
        for r in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's positions
            dst[unsafe_offset=r] = Int32(src[unsafe_offset=r])

    host_parallelize(copy, units)
    _ = len(ids)
    return out^


def descending_order(t: F64P, codes: I32P, has_strata: Bool, n: Int, k: Int) -> List[Int32]:
    """The rows by (stratum, value descending, row index): the order of the tie groups (of `t`) or of the E-order (of
    the entry times)."""
    var neg = List[Float64](length=n, fill=0.0)
    var np_ = F64P(unsafe_from_address=Int(neg.unsafe_ptr()))
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)

    def negate(unit: Int) {imm t, imm np_, imm n, imm chunk}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            np_[unsafe_offset=i] = -t[unsafe_offset=i]

    host_parallelize(negate, units)
    var ids = sort_ids(np_, n)  # value descending, then row index ascending
    if has_strata and k > 1:
        ids = stable_by_code(ids, codes, k)
    _ = len(neg)
    return narrow_ids(ids)


def cox_prepare(x: F64P, t: F64P, e: F64P, w: F64P, codes: I32P, has_strata: Bool, ent: F64P, has_entry: Bool,
                n: Int, p: Int, k: Int, var mean: List[Float64], var std: List[Float64]) -> CoxData:
    """The fit's order, its standardized sorted rows, its tie groups, its stratum bounds and (with left truncation)
    its E-order and the groups' entry bounds."""
    var d = CoxData()
    d.n = n
    d.p = p
    d.k = k
    d.has_entry = has_entry
    d.order = descending_order(t, codes, has_strata, n, k)
    d.x = List[Float64](length=n * p, fill=0.0)
    d.t = List[Float64](length=n, fill=0.0)
    d.e = List[Float64](length=n, fill=0.0)
    d.w = List[Float64](length=n, fill=0.0)
    d.en = List[Float64](length=n if has_entry else 1, fill=0.0)
    d.stratum = List[Int32](length=n, fill=Int32(0))
    d.gstart = List[Int8](length=n, fill=Int8(0))
    d.sstart = List[Int8](length=n, fill=Int8(0))
    var op = _wi(d.order)
    var xw = wp(Int(x))
    var tw = wp(Int(t))
    var ew = wp(Int(e))
    var ww = wp(Int(w))
    var cw = ip(Int(codes))
    var enw = wp(Int(ent))
    var mw = _wf(mean)
    var sdw = _wf(std)
    var xs = _wf(d.x)
    var ts = _wf(d.t)
    var es = _wf(d.e)
    var ws = _wf(d.w)
    var ens = _wf(d.en)
    var st = _wi(d.stratum)
    var gp = _wb(d.gstart)
    var ssp = _wb(d.sstart)
    var units = tasks_for(n, n * (p + 1))
    var chunk = host_predict_chunk(n, units)

    def gather(unit: Int) {imm op, imm xw, imm tw, imm ew, imm ww, imm cw, imm has_strata, imm enw, imm has_entry,
                           imm mw, imm sdw, imm p, imm xs, imm ts, imm es, imm ws, imm st, imm ens, imm n, imm chunk}:
        for r in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's sorted positions
            cox_gather_body(r, op, xw, tw, ew, ww, cw, has_strata, enw, has_entry, mw, sdw, p, xs, ts, es, ws, st,
                            ens)

    host_parallelize(gather, units)

    def flags(unit: Int) {imm n, imm chunk, imm ts, imm st, imm gp, imm ssp}:
        for r in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's sorted positions
            cox_flags_body(r, ts, st, gp, ssp)

    host_parallelize(flags, units)
    d.groups = flag_starts32(I8P(unsafe_from_address=Int(d.gstart.unsafe_ptr())), n)
    # the stratum bounds: read only by the left-truncation steps
    d.sb = flag_starts32(I8P(unsafe_from_address=Int(d.sstart.unsafe_ptr())), n) if has_entry else List[Int32](
        length=1, fill=Int32(0))
    d.group_of = List[Int32](length=n, fill=Int32(0))
    var gop = _wi(d.group_of)
    var grp = _wi(d.groups)
    var n_groups = d.n_groups()
    var g_units = tasks_for(n_groups, n)
    var g_chunk = host_predict_chunk(n_groups, g_units)

    def owners(unit: Int) {imm n_groups, imm g_chunk, imm grp, imm gop}:
        for g in range(unit * g_chunk, min((unit + 1) * g_chunk, n_groups)):  # this task's groups
            for r in range(Int(grp[unsafe_offset=g]), Int(grp[unsafe_offset=g + 1])):  # the group's rows
                gop[unsafe_offset=r] = Int32(g)

    host_parallelize(owners, g_units)
    d.gcount = List[Int32](length=n_groups, fill=Int32(0))
    var gcp = _wi(d.gcount)

    def counts(unit: Int) {imm n_groups, imm g_chunk, imm grp, imm es, imm gcp}:
        for g in range(unit * g_chunk, min((unit + 1) * g_chunk, n_groups)):  # this task's groups
            cox_group_count_body(g, grp, es, gcp)

    host_parallelize(counts, g_units)
    if has_entry:
        var eorder = descending_order(ent, codes, has_strata, n, k)
        var inv = List[Int32](length=n, fill=Int32(0))
        d.epos = List[Int32](length=n, fill=Int32(0))
        d.een = List[Float64](length=n, fill=0.0)
        var eop = _wi(eorder)
        var invp = _wi(inv)
        var epp = _wi(d.epos)
        var eep = _wf(d.een)

        def inverse(unit: Int) {imm op, imm invp, imm n, imm chunk}:
            for r in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's sorted positions
                cox_inverse_body(r, op, invp)

        host_parallelize(inverse, units)

        def place(unit: Int) {imm eop, imm invp, imm enw, imm epp, imm eep, imm n, imm chunk}:
            for q in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's E-order positions
                cox_entry_place_body(q, eop, invp, enw, epp, eep)

        host_parallelize(place, units)
        d.bq = List[Int32](length=n_groups, fill=Int32(-1))
        var bqp = _wi(d.bq)
        var sbp = _wi(d.sb)

        def bounds(unit: Int) {imm n_groups, imm g_chunk, imm grp, imm ts, imm st, imm eep, imm sbp, imm bqp}:
            for g in range(unit * g_chunk, min((unit + 1) * g_chunk, n_groups)):  # this task's groups
                cox_entry_bound_body(g, grp, ts, st, eep, sbp, bqp)

        host_parallelize(bounds, g_units)
        _ = len(eorder)
        _ = len(inv)
    else:
        d.epos = List[Int32](length=1, fill=Int32(0))
        d.een = List[Float64](length=1, fill=0.0)
        d.bq = List[Int32](length=1, fill=Int32(-1))
    d.mean = mean^
    d.std = std^
    return d^


struct CoxStep(Movable):
    """The log-likelihood, gradient (p) and Hessian (p x p, full) at one beta (standardized), unpenalized."""
    var loglik: Float64
    var grad: List[Float64]
    var hess: List[Float64]

    def __init__(out self, p: Int):
        self.loglik = 0.0
        self.grad = List[Float64](length=p, fill=0.0)
        self.hess = List[Float64](length=p * p, fill=0.0)


def cox_step_from_sums(sums: WP64, p: Int) -> CoxStep:
    """The step of the m column sums (loglik, grad, packed Hessian): p x p unpacking, the documented host step."""
    var out = CoxStep(p)
    var sf = F64P(unsafe_from_address=Int(sums))
    out.loglik = sf[unsafe_offset=0]
    for k in range(p):  # small-loop(p: covariates)
        out.grad[k] = sf[unsafe_offset=1 + k]
    for k in range(p):  # small-loop(p x p: the Hessian from its packed triangle)
        for l in range(k, p):
            var v = sf[unsafe_offset=1 + p + tri_index(p, k, l)]
            out.hess[k * p + l] = v
            out.hess[l * p + k] = v
    return out^


trait CoxSteps:
    """What the Newton loop needs from a column: the step at a beta (the host cores or the device)."""

    def evaluate(mut self, beta: List[Float64], ties: Int) raises -> CoxStep:
        ...


struct HostCoxSteps(CoxSteps, Movable):
    """The host column's step: the prepared data and the work matrices, allocated once per fit."""
    var d: CoxData
    var rows: List[Float64]
    var erows: List[Float64]
    var per_group: List[Float64]
    var eta: List[Float64]
    var sums: List[Float64]
    # lane ref-gaps-1: a fit with a tie group of more than COX_TIE_SPLIT events (`split`, found once here) splits
    # that group's Efron terms one per row (`terms`, n x m, zero except the large groups' term rows); 1 word else
    var split: Bool
    var terms: List[Float64]
    # the scans' and sums' work words, sized once per fit like the device column's Scratch (perf-audit-12: they were
    # allocated per scan, 3-5 times per Newton iteration)
    var scratch: HostScanScratch

    def __init__(out self, var d: CoxData):
        var n = d.n
        var p = d.p
        var m = cox_m(p)
        self.rows = List[Float64](length=n * cox_width(p), fill=0.0)
        self.erows = List[Float64](length=n * m if d.has_entry else 1, fill=0.0)
        self.per_group = List[Float64](length=d.n_groups() * m, fill=0.0)
        self.eta = List[Float64](length=n, fill=0.0)
        self.sums = List[Float64](length=m, fill=0.0)
        self.split = cox_has_large_tie(d)
        self.terms = List[Float64](length=n * m if self.split else 1, fill=0.0)
        var g_count = d.n_groups()
        self.scratch = HostScanScratch(max(chunk_count(n) * cox_width(p), chunk_count(g_count) * m), chunk_count(n))
        self.d = d^

    def evaluate(mut self, beta: List[Float64], ties: Int) raises -> CoxStep:
        """loglik, gradient and Hessian of the partial likelihood at `beta` (module docstring), every sum in the
        fixed order of survival/scan.mojo."""
        var n = self.d.n
        var p = self.d.p
        var m = cox_m(p)
        var width = cox_width(p)
        var has_entry = self.d.has_entry
        var ap = _wf(self.rows)
        var eap = _wf(self.erows)
        var etap = _wf(self.eta)
        var xs = _wf(self.d.x)
        var es = _wf(self.d.e)
        var ws = _wf(self.d.w)
        var bw = _wf(beta)
        # a row: its exponential and two operations a word (its product and store); the E-order copy takes the same cut
        var units = tasks_for(n, n * (2 * width + 40))
        var chunk = host_predict_chunk(n, units)

        def terms(unit: Int) {imm n, imm p, imm m, imm width, imm ap, imm etap, imm xs, imm es, imm ws, imm bw,
                              imm chunk}:
            for r in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's sorted positions
                cox_terms_body(r, xs, bw, ws, es, etap, ap, p, m, width)

        host_parallelize(terms, units)
        var ssp = _wb(self.d.sstart)
        if has_entry:
            var epp = _wi(self.d.epos)

            def copy(unit: Int) {imm n, imm m, imm width, imm ap, imm eap, imm epp, imm chunk}:
                for q in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's E-order positions
                    cox_entry_copy_body(q, epp, ap, width, eap, m)

            host_parallelize(copy, units)
            seg_scan_words_in[False](eap, n, m, 0, m, ssp, self.scratch)
        seg_scan_words_in[False](ap, n, width, 0, m, ssp, self.scratch)
        seg_scan_words_in[False](ap, n, width, m, width, _wb(self.d.gstart), self.scratch)
        var n_groups = self.d.n_groups()
        var qp = _wf(self.per_group)
        var grp = _wi(self.d.groups)
        var gcp = _wi(self.d.gcount)
        var bqp = _wi(self.d.bq)
        # one term a group (Breslow) or an event (Efron, at most the rows): a logarithm, and a Hessian word's two divisions
        var g_terms = n if ties == COX_EFRON else n_groups
        var g_units = tasks_for(n_groups, g_terms * (24 * m + 40))
        var g_chunk = host_predict_chunk(n_groups, g_units)
        if self.split and ties == COX_EFRON:
            # lane ref-gaps-1: the fit holds a large tie group (chosen once per fit, tested once per step)
            self._split_groups(ties)
        elif has_entry:

            def groups_e(unit: Int) {imm n_groups, imm g_chunk, imm grp, imm gcp, imm ap, imm eap, imm bqp, imm qp,
                                     imm width, imm m, imm p, imm ties}:
                for g in range(unit * g_chunk, min((unit + 1) * g_chunk, n_groups)):  # this task's groups
                    cox_group_body[True](g, grp, gcp, ap, eap, bqp, qp, width, m, p, ties)

            host_parallelize(groups_e, g_units)
        else:

            def groups(unit: Int) {imm n_groups, imm g_chunk, imm grp, imm gcp, imm ap, imm eap, imm bqp, imm qp,
                                   imm width, imm m, imm p, imm ties}:
                for g in range(unit * g_chunk, min((unit + 1) * g_chunk, n_groups)):  # this task's groups
                    cox_group_body[False](g, grp, gcp, ap, eap, bqp, qp, width, m, p, ties)

            host_parallelize(groups, g_units)
        fixed_column_sums_in(F64P(unsafe_from_address=Int(self.per_group.unsafe_ptr())), n_groups, m,
                             F64P(unsafe_from_address=Int(self.sums.unsafe_ptr())), self.scratch)
        return cox_step_from_sums(_wf(self.sums), p)

    def _split_groups(mut self, ties: Int) raises:
        """The per-group words of a step of a fit with a large tie group (lane ref-gaps-1): the large groups' Efron
        terms one per row (`cox_tie_term_body`, row tasks on the host cores), their segmented scan over the groups
        (survival/scan.mojo's fixed order), then every group's words (`cox_group_split_body`)."""
        var n = self.d.n
        var p = self.d.p
        var m = cox_m(p)
        var width = cox_width(p)
        var ap = _wf(self.rows)
        var eap = _wf(self.erows)
        var tp = _wf(self.terms)
        var gop = _wi(self.d.group_of)
        var grp = _wi(self.d.groups)
        var gcp = _wi(self.d.gcount)
        var bqp = _wi(self.d.bq)
        var qp = _wf(self.per_group)
        var has_entry = self.d.has_entry
        var units = tasks_for(n, n * (24 * m + 40))  # a term a row, `evaluate`'s cost of one
        var chunk = host_predict_chunk(n, units)

        def term_rows(unit: Int) {imm n, imm chunk, imm gop, imm grp, imm gcp, imm ap, imm eap, imm bqp, imm tp,
                                  imm width, imm m, imm p, imm has_entry}:
            for r in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's sorted positions
                if has_entry:
                    cox_tie_term_body[True](r, gop, grp, gcp, ap, eap, bqp, tp, width, m, p)
                else:
                    cox_tie_term_body[False](r, gop, grp, gcp, ap, eap, bqp, tp, width, m, p)

        host_parallelize(term_rows, units)
        seg_scan_words_in[False](tp, n, m, 0, m, _wb(self.d.gstart), self.scratch)
        var n_groups = self.d.n_groups()
        var g_units = tasks_for(n_groups, n * (24 * m + 40))  # the groups below the split run their terms here
        var g_chunk = host_predict_chunk(n_groups, g_units)

        def groups(unit: Int) {imm n_groups, imm g_chunk, imm grp, imm gcp, imm ap, imm eap, imm bqp, imm qp, imm tp,
                               imm width, imm m, imm p, imm ties, imm has_entry}:
            for g in range(unit * g_chunk, min((unit + 1) * g_chunk, n_groups)):  # this task's groups
                if has_entry:
                    cox_group_split_body[True](g, grp, gcp, ap, eap, bqp, qp, tp, width, m, p, ties)
                else:
                    cox_group_split_body[False](g, grp, gcp, ap, eap, bqp, qp, tp, width, m, p, ties)

        host_parallelize(groups, g_units)


def cox_has_large_tie(d: CoxData) -> Bool:
    """Whether a tie group of the fit has more than COX_TIE_SPLIT events (once per fit, group tasks on the host
    cores, one flag word per task)."""
    var n_groups = d.n_groups()
    if n_groups < 1:
        return False
    var g_units = tasks_for(n_groups, n_groups)
    var g_chunk = host_predict_chunk(n_groups, g_units)
    var flags = List[Int32](length=g_units, fill=Int32(0))
    var fp = _wi(flags)
    var gcp = _wi(d.gcount)

    def scan(unit: Int) {imm n_groups, imm g_chunk, imm gcp, imm fp}:
        for g in range(unit * g_chunk, min((unit + 1) * g_chunk, n_groups)):  # this task's groups
            cox_tie_any_body(g, gcp, fp.unsafe_offset(unit))

    host_parallelize(scan, g_units)
    var any = False
    for u in range(g_units):  # small-loop(the tasks' flag words)
        if flags[u] != 0:
            any = True
    return any


# ---------------------------------------------------------------- the penalty and the p x p algebra (host)


#: -D MOJOLEARN_SURVIVAL_FAST_COX_ONE_SOFTPLUS (default off, no A/B yet: docs/plans/OPEN_WORK_0.9.2.md section G): the l1 penalty's
#: softplus and tanh by core/tails64.mojo's bodies, which cost one division more a softplus, for each coefficient in every
#: iteration. The two forms differ below the last digit of the penalty (log(1 + e^-|y|) is added to |y|).
comptime COX_ONE_SOFTPLUS = is_defined["MOJOLEARN_SURVIVAL_FAST_COX_ONE_SOFTPLUS"]()


@always_inline
def _log1p_exp(y: Float64) -> Float64:
    """log(1 + e^y), stable."""
    comptime if COX_ONE_SOFTPLUS:
        return softplus64(y)
    else:
        if y > 0.0:
            return y + logd(1.0 + expd(-y))
        return logd(1.0 + expd(y))


@always_inline
def _tanh_half(y: Float64) -> Float64:
    """tanh(y / 2) = (1 - e^-y) / (1 + e^-y), stable."""
    comptime if COX_ONE_SOFTPLUS:
        return tanh64(0.5 * y)
    else:
        if y >= 0.0:
            var z = expd(-y)
            return (1.0 - z) / (1.0 + z)
        var z = expd(y)
        return (z - 1.0) / (z + 1.0)


def cox_penalize(mut step: CoxStep, beta: List[Float64], pen: List[Float64], l1: Float64, a: Float64, p: Int, n: Int):
    """Subtract the elastic-net penalty (module docstring: n times the per-subject form, as lifelines) and its
    gradient and diagonal Hessian."""
    # lifelines 0.30.3 fitters/coxph_fitter.py:1474-1476: n * (penalizer * (l1_ratio * soft_abs(beta, a)
    # + 0.5 * (1 - l1_ratio) * beta**2)).sum(); the L1 term is NOT halved (api-gaps-tab, 2026-11-29: it was n / 2)
    var n_f = Float64(n)
    for k in range(p):  # small-loop(p: coefficients)
        var c = mul(n_f, pen[k])
        if c == 0.0:
            continue
        var b = beta[k]
        var ab = mul(a, b)
        var soft = (_log1p_exp(-ab) + _log1p_exp(ab)) / a
        var th = _tanh_half(ab)
        step.loglik -= mul(c, mul(0.5 * (1.0 - l1), mul(b, b)) + mul(l1, soft))
        step.grad[k] -= mul(c, mul(1.0 - l1, b) + mul(l1, th))
        step.hess[k * p + k] -= mul(c, (1.0 - l1) + mul(l1, mul(0.5 * a, 1.0 - mul(th, th))))


def cholesky(a: List[Float64], p: Int) raises -> List[Float64]:
    """The lower Cholesky factor of the symmetric positive definite p x p matrix `a` (its lower triangle; what is above it is
    a's own and not read): cholesky/chol_cell.mojo `chol_factor64`; raises when the matrix is not."""
    var lower = a.copy()
    if chol_factor64(lower, p, p) != 0:
        raise Error("ValueError: CoxPHFitter: the Hessian is not negative definite (convergence halted); the "
                    + "covariates may be collinear or a column may separate the events: try a penalizer")
    return lower^


# ---------------------------------------------------------------- Newton-Raphson (host driver of either column)


struct CoxOptions(Copyable, Movable):
    """The Newton loop's settings. `soft_base` (the softabs sharpness a_i = soft_base^i) and `min_step` (the step
    size at or below which the loop stops unconverged) are CoxPHFitter's 1.3 and 1e-5 by default; lifelines'
    CoxTimeVaryingFitter uses 1.5 and 1e-4 (cox_time_varying_fitter.py `_newton_raphson_for_efron_model`:
    `penalizer(beta, 1.5**i)`, `step_size <= 0.0001`; audit-new-biomed, 2026-12-06)."""
    var ties: Int
    var l1_ratio: Float64
    var step_size: Float64
    var precision: Float64
    var r_precision: Float64
    var max_steps: Int
    var soft_base: Float64
    var min_step: Float64

    def __init__(out self, ties: Int, l1_ratio: Float64, step_size: Float64, precision: Float64,
                 r_precision: Float64, max_steps: Int, soft_base: Float64 = 1.3, min_step: Float64 = 0.00001):
        self.ties = ties
        self.l1_ratio = l1_ratio
        self.step_size = step_size
        self.precision = precision
        self.r_precision = r_precision
        self.max_steps = max_steps
        self.soft_base = soft_base
        self.min_step = min_step


struct CoxNewton(Movable):
    """The fit in standardized units: beta, the last (penalized) loglik, gradient and Hessian, the iteration count
    and whether a convergence rule stopped it."""
    var beta: List[Float64]
    var step: CoxStep
    var iterations: Int
    var converged: Bool

    def __init__(out self, var beta: List[Float64], var step: CoxStep, iterations: Int, converged: Bool):
        self.beta = beta^
        self.step = step^
        self.iterations = iterations
        self.converged = converged


def _decreasing(norms: List[Float64]) -> Bool:
    var c = len(norms)
    return norms[c - 2] < norms[c - 3] and norms[c - 1] < norms[c - 2]


def cox_newton[S: CoxSteps](mut steps: S, p: Int, n: Int, var beta: List[Float64], pen: List[Float64],
                            opts: CoxOptions) raises -> CoxNewton:
    """Newton-Raphson with lifelines' step sizer (module docstring) over a column's steps."""
    var delta = List[Float64](length=p, fill=0.0)
    var step_size = opts.step_size
    var initial = opts.step_size
    var temper = False
    var norms = List[Float64]()
    var previous = 0.0
    var i = 0
    var any_pen = False
    for k in range(p):  # small-loop(p: coefficients)
        if pen[k] != 0.0:
            any_pen = True
    var log_base = logd(opts.soft_base)
    while True:  # driver-loop: over Newton iterations
        for k in range(p):  # small-loop(p: coefficients)
            beta[k] += mul(step_size, delta[k])
        i += 1
        var step = steps.evaluate(beta, opts.ties)
        if any_pen:
            var a = expd(mul(Float64(i), log_base))
            cox_penalize(step, beta, pen, opts.l1_ratio, a, p, n)
        if not (abs(step.loglik) < 1.0e308):
            raise Error("ValueError: CoxPHFitter: the log-likelihood is not finite (convergence halted); the "
                        + "covariates may separate the events: try a penalizer or rescale them")
        var neg = List[Float64](length=p * p, fill=0.0)
        for q in range(p * p):  # small-loop(p x p)
            neg[q] = -step.hess[q]
        var solved = List[Float64]()
        if p > 0:
            solved = step.grad.copy()
            chol_solve64(cholesky(neg, p), p, p, solved)
        var norm2 = 0.0
        var decrement = 0.0
        for k in range(p):  # small-loop(p: coefficients)
            norm2 += mul(solved[k], solved[k])
            decrement += mul(step.grad[k], solved[k])
        var norm_delta = sqrt(norm2)
        decrement = 0.5 * decrement
        delta = solved^
        var stop = False
        var success = False
        if norm_delta < opts.precision:
            stop = True
            success = True
        elif previous != 0.0 and abs(step.loglik - previous) / (-previous) < opts.r_precision:
            stop = True
            success = True
        elif decrement < opts.precision:
            stop = True
            success = True
        elif i >= opts.max_steps:
            stop = True
        elif step_size <= opts.min_step:
            stop = True
        elif abs(step.loglik) < 0.0001 and norm_delta > 1.0:
            # lifelines 0.30.3 coxph_fitter.py:1588-1594: a log-likelihood near 0 with a large step (complete
            # separation) stops unconverged (lifelines also warns; the fit reports converged_ = False)
            stop = True
        if stop:
            return CoxNewton(beta^, step^, i, success)
        previous = step.loglik
        # lifelines' StepSizer.update
        norms.append(norm_delta)
        if temper:
            step_size = min(mul(step_size, 1.3), initial)
        if norm_delta >= 15.0:
            step_size = mul(step_size, 0.1)
            temper = True
        elif norm_delta > 5.0:
            step_size = mul(step_size, 0.25)
            temper = True
        if len(norms) >= 3:
            if _decreasing(norms):
                step_size = min(mul(step_size, 1.3), 1.0)
            else:
                step_size = mul(step_size, 0.98)
    raise Error("RuntimeError: CoxPHFitter: the Newton loop ended without a result")


# ---------------------------------------------------------------- after the fit (host column)


struct CoxRisk(Movable):
    """Per tie group of the fitted model: its stratum, time, weighted events Dw, risk sum R0 and R1 (p); eta per
    sorted row."""
    var count: Int
    var stratum: List[Int32]
    var time: List[Float64]
    var dw: List[Float64]
    var r0: List[Float64]
    var r1: List[Float64]
    var eta: List[Float64]

    def __init__(out self):
        self.count = 0
        self.stratum = List[Int32]()
        self.time = List[Float64]()
        self.dw = List[Float64]()
        self.r0 = List[Float64]()
        self.r1 = List[Float64]()
        self.eta = List[Float64]()


def cox_risk(d: CoxData, beta: List[Float64]) -> CoxRisk:
    """The fitted model's risk sums per tie group (one risk scan at beta; less the late entrants' with left
    truncation)."""
    var n = d.n
    var p = d.p
    var width = 2 + p
    var rows = List[Float64](length=n * width, fill=0.0)
    var erows = List[Float64](length=n * (1 + p) if d.has_entry else 1, fill=0.0)
    var ap = _wf(rows)
    var eap = _wf(erows)
    var out = CoxRisk()
    out.eta = List[Float64](length=n, fill=0.0)
    var etap = _wf(out.eta)
    var bw = _wf(beta)
    var xs = _wf(d.x)
    var es = _wf(d.e)
    var ws = _wf(d.w)
    var units = tasks_for(n, n * (4 * width + 40))  # a row: its exponential, eta's terms and its risk words
    var chunk = host_predict_chunk(n, units)

    def terms(unit: Int) {imm n, imm p, imm ap, imm etap, imm xs, imm es, imm ws, imm bw, imm chunk}:
        for r in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's sorted positions
            cox_risk_terms_body(r, xs, bw, ws, es, etap, ap, p)

    host_parallelize(terms, units)
    var ssp = _wb(d.sstart)
    if d.has_entry:
        var epp = _wi(d.epos)

        def copy(unit: Int) {imm n, imm p, imm width, imm ap, imm eap, imm epp, imm chunk}:
            for q in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's E-order positions
                cox_entry_copy_body(q, epp, ap, width, eap, 1 + p)

        host_parallelize(copy, units)
        seg_scan_words[False](eap, n, 1 + p, 0, 1 + p, ssp)
    seg_scan_words[False](ap, n, width, 0, 1 + p, ssp)
    seg_scan_words[False](ap, n, width, 1 + p, width, _wb(d.gstart))
    var n_groups = d.n_groups()
    out.count = n_groups
    out.stratum = List[Int32](length=n_groups, fill=Int32(0))
    out.time = List[Float64](length=n_groups, fill=0.0)
    out.dw = List[Float64](length=n_groups, fill=0.0)
    out.r0 = List[Float64](length=n_groups, fill=0.0)
    out.r1 = List[Float64](length=n_groups * p, fill=0.0)
    var grp = _wi(d.groups)
    var bqp = _wi(d.bq)
    var sp = _wi(d.stratum)
    var ts = _wf(d.t)
    var osp = _wi(out.stratum)
    var otp = _wf(out.time)
    var odp = _wf(out.dw)
    var o0 = _wf(out.r0)
    var o1 = _wf(out.r1)
    var g_units = tasks_for(n_groups, n_groups * width)
    var g_chunk = host_predict_chunk(n_groups, g_units)
    var has_entry = d.has_entry

    def take(unit: Int) {imm n_groups, imm g_chunk, imm grp, imm ap, imm eap, imm bqp, imm sp, imm ts, imm p,
                         imm osp, imm otp, imm odp, imm o0, imm o1, imm has_entry}:
        for g in range(unit * g_chunk, min((unit + 1) * g_chunk, n_groups)):  # this task's groups
            if has_entry:
                cox_risk_take_body[True](g, grp, ap, eap, bqp, sp, ts, p, osp, otp, odp, o0, o1)
            else:
                cox_risk_take_body[False](g, grp, ap, eap, bqp, sp, ts, p, osp, otp, odp, o0, o1)

    host_parallelize(take, g_units)
    _ = len(rows)
    _ = len(erows)
    return out^


def cox_lifelines_order(d: CoxData) -> List[Int32]:
    """The sorted positions r of the fit in lifelines' row order L (THE ROW FORM OF THE SCORE RESIDUALS): by
    (stratum, duration ascending, event flag ascending, caller row index), as three stable sorts from the caller's
    row order (event flag, then duration, then stratum). The device column builds the same order with its radix
    sorter (survival/survival_device.mojo `_dev_sandwich`, its branch without entry times); the order is unique (the row index breaks every
    tie), so both columns hold the same positions. Once per robust fit."""
    var n = d.n
    var inv = List[Int](length=n, fill=0)
    var keys = List[Float64](length=n, fill=0.0)
    var ivp = WP(unsafe_from_address=Int(inv.unsafe_ptr()))
    var kw = _wf(keys)
    var op = _wi(d.order)
    var es = _wf(d.e)
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)

    def scatter(unit: Int) {imm n, imm chunk, imm op, imm ivp, imm es, imm kw}:
        for r in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's sorted positions
            cox_inverse_order_body(r, op, ivp)
            cox_event_key_body(r, es, kw)

    host_parallelize(scatter, units)
    # inv lists the sorted positions in the caller's row order; each pass sorts by one key, ties in the current order
    var ids = _stable_by_key(inv, F64P(unsafe_from_address=Int(keys.unsafe_ptr())))
    ids = _stable_by_key(ids, F64P(unsafe_from_address=Int(d.t.unsafe_ptr())))
    if d.k > 1:
        ids = stable_by_code(ids, I32P(unsafe_from_address=Int(d.stratum.unsafe_ptr())), d.k)
    _ = len(inv)
    _ = len(keys)
    return narrow_ids(ids)


def _stable_by_key(ids: List[Int], key: F64P) -> List[Int]:
    """`ids` reordered by key[ids[q]] ascending, ties in their current order (`sort_ids` breaks ties by position)."""
    var n = len(ids)
    var kp = List[Float64](length=n, fill=0.0)
    var kpw = F64P(unsafe_from_address=Int(kp.unsafe_ptr()))
    var idp = WP(unsafe_from_address=Int(ids.unsafe_ptr()))
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)

    def take(unit: Int) {imm n, imm chunk, imm kpw, imm idp, imm key}:
        for q in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's positions
            kpw[unsafe_offset=q] = key[unsafe_offset=idp[unsafe_offset=q]]

    host_parallelize(take, units)
    var perm = sort_ids(kpw, n)
    var out = List[Int](length=n, fill=0)
    var outp = WP(unsafe_from_address=Int(out.unsafe_ptr()))
    var pp = WP(unsafe_from_address=Int(perm.unsafe_ptr()))

    def compose(unit: Int) {imm n, imm chunk, imm outp, imm idp, imm pp}:
        for q in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's positions
            outp[unsafe_offset=q] = idp[unsafe_offset=pp[unsafe_offset=q]]

    host_parallelize(compose, units)
    _ = len(kp)
    _ = len(perm)
    _ = len(ids)
    return out^


def cox_score_residuals(d: CoxData, risk: CoxRisk) -> List[Float64]:
    """The weighted score residuals w_i r_i (n x p, in the caller's row order; standardized units). Without entry
    times: lifelines' row form (THE ROW FORM OF THE SCORE RESIDUALS above; lane SFIX2). With entry times, the Breslow
    form over tie groups: r_i = e_i (x_i - a(t_i)) - e^eta_i (x_i C0 - C1), a = R1 / R0, C0 and C1 the sums over the
    event groups of the row's stratum in its at-risk interval (entry, t_i] of Dw / R0 and Dw R1 / R0^2."""
    var n = d.n
    var p = d.p
    var width = 1 + p
    var res = List[Float64](length=n * p, fill=0.0)
    var resp = _wf(res)
    if not d.has_entry:
        var lpos = cox_lifelines_order(d)
        var la = List[Float64](length=n * width, fill=0.0)
        var lb = List[Float64](length=n * width, fill=0.0)
        var fa = List[Int8](length=n, fill=Int8(0))
        var fb = List[Int8](length=n, fill=Int8(0))
        var lp = _wi(lpos)
        var lop = _wi(d.order)
        var lst = _wi(d.stratum)
        var lxs = _wf(d.x)
        var les = _wf(d.e)
        var lws = _wf(d.w)
        var leta = _wf(risk.eta)
        var ap = _wf(la)
        var bpp = _wf(lb)
        var fap = _wb(fa)
        var fbp = _wb(fb)
        var l_units = tasks_for(n, n * (12 * width + 40))  # a row: an exponential; a covariate: a division, products
        var l_chunk = host_predict_chunk(n, l_units)

        def lfill(unit: Int) {imm n, imm p, imm l_chunk, imm lp, imm lst, imm lxs, imm lws, imm leta, imm ap,
                              imm fap}:
            for u in range(unit * l_chunk, min((unit + 1) * l_chunk, n)):  # this task's reversed L positions
                cox_lrow_fill_body(u, n, p, lp, lst, lxs, lws, leta, ap, fap)

        host_parallelize(lfill, l_units)
        seg_scan_words[False](ap, n, width, 0, width, fap)

        def lhaz(unit: Int) {imm n, imm p, imm l_chunk, imm lp, imm lst, imm les, imm lws, imm ap, imm bpp, imm fbp}:
            for q in range(unit * l_chunk, min((unit + 1) * l_chunk, n)):  # this task's L positions
                cox_lrow_hazard_body(q, n, p, lp, lst, les, lws, ap, bpp, fbp)

        host_parallelize(lhaz, l_units)
        seg_scan_words[False](bpp, n, width, 0, width, fbp)

        def lres(unit: Int) {imm n, imm p, imm l_chunk, imm lp, imm lop, imm lxs, imm les, imm lws, imm leta, imm ap,
                             imm bpp, imm resp}:
            for q in range(unit * l_chunk, min((unit + 1) * l_chunk, n)):  # this task's L positions
                cox_lrow_resid_body(q, n, p, lp, lop, lxs, les, lws, leta, ap, bpp, resp)

        host_parallelize(lres, l_units)
        _ = len(lpos)
        _ = len(la)
        _ = len(lb)
        _ = len(fa)
        _ = len(fb)
        return res^
    var g_count = risk.count
    var rev = List[Float64](length=g_count * width, fill=0.0)
    var flags = List[Int8](length=g_count, fill=Int8(0))
    var rp = _wf(rev)
    var fp = _wb(flags)
    var osp = _wi(risk.stratum)
    var odp = _wf(risk.dw)
    var o0 = _wf(risk.r0)
    var o1 = _wf(risk.r1)
    var g_units = tasks_for(g_count, g_count * width)
    var g_chunk = host_predict_chunk(g_count, g_units)

    def fill(unit: Int) {imm g_count, imm g_chunk, imm p, imm rp, imm fp, imm osp, imm odp, imm o0, imm o1}:
        for gg in range(unit * g_chunk, min((unit + 1) * g_chunk, g_count)):  # this task's reversed positions
            cox_resid_fill_body(gg, g_count, p, rp, fp, osp, odp, o0, o1)

    host_parallelize(fill, g_units)
    seg_scan_words[False](rp, g_count, width, 0, width, fp)
    var ce = List[Int32](length=n, fill=Int32(-1))
    var cep = _wi(ce)
    var op = _wi(d.order)
    var gop = _wi(d.group_of)
    var xs = _wf(d.x)
    var es = _wf(d.e)
    var ws = _wf(d.w)
    var etap = _wf(risk.eta)
    var units = tasks_for(n, n * (12 * p + 40))  # a row: an exponential; a covariate: a division, products
    var chunk = host_predict_chunk(n, units)
    var sp = _wi(d.stratum)
    var sbp = _wi(d.sb)
    var gtp = _wf(risk.time)
    var ens = _wf(d.en)

    def entry_c(unit: Int) {imm n, imm chunk, imm sp, imm sbp, imm gop, imm gtp, imm ens, imm g_count, imm cep}:
        for r in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's sorted positions
            cox_entry_c_body(r, sp, sbp, gop, gtp, ens, g_count, cep)

    host_parallelize(entry_c, units)

    def resid_e(unit: Int) {imm n, imm p, imm chunk, imm op, imm gop, imm xs, imm es, imm ws, imm etap, imm rp,
                            imm o0, imm o1, imm cep, imm resp, imm g_count}:
        for r in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's sorted positions
            cox_resid_body[True](r, op, gop, xs, es, ws, etap, rp, o0, o1, cep, resp, g_count, p)

    host_parallelize(resid_e, units)
    _ = len(rev)
    _ = len(flags)
    _ = len(ce)
    return res^
