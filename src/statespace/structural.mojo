# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Structural time-series models (statsmodels' UnobservedComponents) fitted by maximum likelihood (lane nf-kalman,
2026-12-01): ONE body fits one series whole (the likelihood, the optimizer, the smoother), called by the device
kernel (one thread per series) and the host column (one task per block of series). No launch, no allocation.

THE MODEL. y_t = level_t + seasonal_t + e_t, e ~ N(0, s2_irregular);
level_{t+1} = level_t + trend_t + u_t (u ~ N(0, s2_level) when the level is stochastic, else 0);
trend_{t+1} = trend_t + v_t; seasonal_{t+1} = -(seasonal_t + ... + seasonal_{t-s+2}) + w_t (the dummy form of
period s, s - 1 states). The state is (level[, trend][, seasonal_1 .. seasonal_{s-1}]), at most 16 words; every state
is diffuse at the start. The parameters are the variances, in statsmodels' order: irregular, level, trend, seasonal
(each only when its component is stochastic).

THE LIKELIHOOD (exact diffuse). The first steps run the information filter from zero information
(statespace/kalman.mojo's predict: M = F^{-T} Y F^{-1}, Y_p = (I + M Q)^{-1} M; the update adds h h' / s2_irregular);
PINNED DECISION: at the first step after which as many observations as states have been seen and the information
matrix inverts (Gauss-Jordan, statespace/mat.mojo), the state's mean and covariance are taken from it and the
covariance filter continues. The steps up to and including that one are the burn (statsmodels' loglikelihood_burn)
and add nothing; the rest add their Gaussian terms (the linear filter's update), summed as a fixed tree.

THE OPTIMIZER. Nelder-Mead over theta_i = log(variance_i / scale), scale the variance of the series' first
differences (1 for a constant series; PINNED). Coefficients 1, 2, 1/2, 1/2; the start is every variance = scale / k
(or the caller's start), the simplex steps 0.5 in theta; theta is clamped to [-30, 30]. PINNED DECISIONS: the vertices
are ordered by their objective words with ties kept in index order (a stable insertion sort); a failed likelihood
(a refusal inside the filter) is +inf; the stopping test is f_worst - f_best <= 1e-6 (|f_best| + 1) and every
|theta_i - theta_best| <= 1e-5, on the words; at most `maxiter` iterations.

THE SMOOTHER. At the fitted variances the linear filter and the RTS smoother run over the whole series with an
approximate diffuse start (zero mean, covariance 1e6 x scale x I, statsmodels' default `use_exact_diffuse=False`
prior); the smoothed states and covariances are returned transposed to statsmodels' (k_states, nobs) layout.
"""
from statespace.arith import SP, sadd, ssub, smul, sdiv, slog, sexp, sload, is_missing, tdot, tree_sum
from statespace.mat import mirror_lower, copy_words, gj_inverse, mat_mul
from statespace.request import (
    ss_status, SS_ST_UC_FAILED, SS_UC_LEVEL, SS_UC_TREND, SS_UC_STOCH_LEVEL, SS_UC_STOCH_TREND,
    SS_UC_STOCH_SEASONAL, SS_UC_IRREGULAR, SS_X_INNOV, SS_X_SCOV, SS_X_GAIN, SS_X_PRED,
)
from statespace.kalman import (
    wmat, wvec, kf_predict, kf_update, kf_filter_one, kf_smooth_one, W_PP, W_PF, W_KT, W_A, W_LP, W_D, W_E, W_G,
    W_AUG, W_T, V_XP, V_XF, V_U, V_C, V_DX, V_T1,
)
from statespace.nonlinear import wsig

comptime W_UF = 14  # F
comptime W_UQ = 15  # Q
comptime W_UP0 = 16  # the smoother's prior covariance
comptime W_UV = 17  # h (n), r (1), zero offsets (n), zero observation offset (1), zero mean (n)
comptime UC_DIFFUSE = Float32(1.0e6)
comptime UC_THETA_MAX = Float32(30.0)
#: the objective of a failed likelihood (PINNED: a finite word above every likelihood the filter returns)
comptime UC_FAIL = Float32(3.0e38)

#: the extra outputs per series after the k variances: llf, aic, bic, nobs used, iterations, converged
comptime UC_EXTRA = 6


@always_inline
def uc_states(flags: Int, period: Int) -> Int:
    var n = 1
    if (flags & SS_UC_TREND) != 0:
        n += 1
    if period >= 2:
        n += period - 1
    return n


@always_inline
def uc_params(flags: Int, period: Int) -> Int:
    var k = 0
    if (flags & SS_UC_IRREGULAR) != 0:
        k += 1
    if (flags & SS_UC_STOCH_LEVEL) != 0:
        k += 1
    if (flags & SS_UC_TREND) != 0 and (flags & SS_UC_STOCH_TREND) != 0:
        k += 1
    if period >= 2 and (flags & SS_UC_STOCH_SEASONAL) != 0:
        k += 1
    return k


@always_inline
def uc_posdef(flags: Int, period: Int) -> Int:
    """statsmodels' k_posdef: the state disturbances, one per stochastic state component (level, trend, seasonal:
    the variances but the irregular's), the rows of smoothed_state_disturbance."""
    var k = uc_params(flags, period)
    if (flags & SS_UC_IRREGULAR) != 0:
        k -= 1
    return k


@always_inline
def _uc_disturbance_put[W: Int](b: Int, nt: Int, n: Int, flags: Int, period: Int, f: SP, bo: SP, sm: SP, dst: SP):
    """statsmodels' smoothed_state_disturbance of series b (task T10): E[eta_t | y] for each stochastic component
    (level, trend, seasonal, in that order: k_posdef rows of nt words at dst + b k_posdef nt), the smoothed transition
    residual x_s,t+1 - F x_s,t - b of that component's state (eta enters the state through statsmodels' selection
    matrix, one unit column per component), 0 at the last step (statsmodels' r_T = 0). `sm` the series' smoothed
    means, nt x n time first (`kf_smooth_one`'s in-place result)."""
    var kpd = uc_posdef(flags, period)
    var s0 = 2 if (flags & SS_UC_TREND) != 0 else 1
    var row = 0
    for comp in range(3):  # small-loop(the three stochastic components a structural model can have)
        var si = -1
        if comp == 0 and (flags & SS_UC_STOCH_LEVEL) != 0:
            si = 0
        elif comp == 1 and (flags & SS_UC_TREND) != 0 and (flags & SS_UC_STOCH_TREND) != 0:
            si = 1
        elif comp == 2 and period >= 2 and (flags & SS_UC_STOCH_SEASONAL) != 0:
            si = s0
        if si < 0:
            continue
        var o = dst + (b * kpd + row) * nt
        for t in range(nt - 1):  # the steps (independent: one dot each)
            o[t] = ssub(sm[(t + 1) * n + si], sadd(tdot[W](f + si * n, 1, sm + t * n, 1, n), sload(bo, si)))
        if nt > 0:
            o[nt - 1] = Float32(0.0)
        row += 1


@always_inline
def _uc_static(flags: Int, period: Int, n: Int, f: SP, v: SP):
    """F and the fixed vectors (h, zero offsets, zero mean); r is set per evaluation."""
    var trend = (flags & SS_UC_TREND) != 0
    var s0 = 2 if trend else 1
    for i in range(n * n):
        f[i] = Float32(0.0)
    f[0] = Float32(1.0)
    if trend:
        f[1] = Float32(1.0)
        f[n + 1] = Float32(1.0)
    if period >= 2:
        for j in range(period - 1):
            f[s0 * n + s0 + j] = Float32(-1.0)
        for i in range(1, period - 1):
            f[(s0 + i) * n + s0 + i - 1] = Float32(1.0)
    for i in range(3 * n + 2):
        v[i] = Float32(0.0)
    v[0] = Float32(1.0)
    if period >= 2:
        v[s0] = Float32(1.0)


@always_inline
def _uc_vars(flags: Int, period: Int, n: Int, theta: SP, scale: Float32, q: SP, v: SP, var_out: SP):
    """Q, r = s2_irregular (v[n]) and the k variances (var_out) of theta (module docstring)."""
    var trend = (flags & SS_UC_TREND) != 0
    var s0 = 2 if trend else 1
    for i in range(n * n):
        q[i] = Float32(0.0)
    var at = 0
    v[n] = Float32(0.0)
    if (flags & SS_UC_IRREGULAR) != 0:
        var s2 = smul(scale, sexp(theta[at]))
        var_out[at] = s2
        v[n] = s2
        at += 1
    if (flags & SS_UC_STOCH_LEVEL) != 0:
        var s2 = smul(scale, sexp(theta[at]))
        var_out[at] = s2
        q[0] = s2
        at += 1
    if trend and (flags & SS_UC_STOCH_TREND) != 0:
        var s2 = smul(scale, sexp(theta[at]))
        var_out[at] = s2
        q[n + 1] = s2
        at += 1
    if period >= 2 and (flags & SS_UC_STOCH_SEASONAL) != 0:
        var s2 = smul(scale, sexp(theta[at]))
        var_out[at] = s2
        q[s0 * n + s0] = s2


@always_inline
def uc_loglik[W: Int](nt: Int, n: Int, nb: Int, y: SP, lt: SP, ws: SP, res: SP) -> Int:
    """The exact diffuse log-likelihood of the series y (nt words) at the model in ws (F, Q, h, r; F^{-1} in W_LP):
    res[0] = llf, res[1] = the observations it sums. Returns 0, or 1 when the filter refuses or the series never
    leaves the burn (module docstring)."""
    return _uc_loglik_body[W, False](nt, n, nb, y, lt, ws, res, lt)


@always_inline
def _uc_loglik_body[W: Int, KT: Bool](nt: Int, n: Int, nb: Int, y: SP, lt: SP, ws: SP, res: SP, terms: SP) -> Int:
    """`uc_loglik`'s one body; with KT (statsmodels' llf_obs asked: task T10) the nt terms are copied to `terms`
    before their in-place tree sum (0 in the diffuse burn, which adds nothing here; their tree sum is llf)."""
    var f = wmat(ws, nb, W_UF)
    var q = wmat(ws, nb, W_UQ)
    var v = wmat(ws, nb, W_UV)
    var h = v
    var r = v[n]
    var bo = v + n + 1
    var dof = v + 2 * n + 1
    var finv = wmat(ws, nb, W_LP)
    var yp = wmat(ws, nb, W_E)
    var yf = wmat(ws, nb, W_D)
    var mm = wmat(ws, nb, W_A)
    var a2 = wmat(ws, nb, W_T)
    var g = wmat(ws, nb, W_G)
    var aug = wmat(ws, nb, W_AUG)
    var t1 = wmat(ws, nb, W_KT)
    var vyp = wvec(ws, nb, V_U)
    var vyf = wvec(ws, nb, V_C)
    var u = wvec(ws, nb, V_DX)
    var xp = wvec(ws, nb, V_XP)
    var xf = wvec(ws, nb, V_XF)
    var pp = wmat(ws, nb, W_PP)
    var pf = wmat(ws, nb, W_PF)
    var diffuse = True
    var seen = 0
    var used = 0
    for i in range(n * n):
        yf[i] = Float32(0.0)
    for i in range(n):
        vyf[i] = Float32(0.0)
    for t in range(nt):  # the recursion over time (serial by nature)
        var z = y[t]
        lt[t] = Float32(0.0)
        if diffuse:
            if t == 0:
                for i in range(n * n):
                    yp[i] = Float32(0.0)
                for i in range(n):
                    vyp[i] = Float32(0.0)
            else:
                mat_mul[W](yf, finv, t1, n, n, n)
                for i in range(n):
                    for j in range(i + 1):
                        mm[i * n + j] = tdot[W](finv + i, n, t1 + j, n, n)
                mirror_lower(mm, n)
                for i in range(n):
                    for j in range(n):
                        var one = Float32(1.0) if i == j else Float32(0.0)
                        a2[i * n + j] = sadd(one, tdot[W](mm + i * n, 1, q + j, n, n))
                if gj_inverse[W](a2, n, aug, g) != 0:
                    return 1
                for i in range(n):
                    for j in range(i + 1):
                        yp[i * n + j] = tdot[W](g + i * n, 1, mm + j, n, n)
                mirror_lower(yp, n)
                for i in range(n):
                    u[i] = tdot[W](finv + i, n, vyf, 1, n)
                for i in range(n):
                    vyp[i] = tdot[W](g + i * n, 1, u, 1, n)
            if is_missing(z):
                copy_words(yf, yp, n * n)
                copy_words(vyf, vyp, n)
            else:
                seen += 1
                var zf = sload(y, t)
                for i in range(n):
                    var hi = sdiv(h[i], r)
                    for j in range(i + 1):
                        yf[i * n + j] = sadd(yp[i * n + j], smul(hi, h[j]))
                    vyf[i] = sadd(vyp[i], smul(hi, zf))
                mirror_lower(yf, n)
            if seen >= n and gj_inverse[W](yf, n, aug, pf) == 0:
                mirror_lower(pf, n)
                for i in range(n):
                    xf[i] = tdot[W](pf + i * n, 1, vyf, 1, n)
                diffuse = False
            continue
        kf_predict[W](n, nb, f, q, bo, xf, pf, xp, pp, ws)
        if is_missing(z):
            copy_words(xf, xp, n)
            copy_words(pf, pp, n * n)
            continue
        if kf_update[W](n, 1, nb, y + t, h, v + n, dof, xp, pp, xf, pf, ws) != 0:
            return 1
        var term = wvec(ws, nb, V_T1)
        lt[t] = term[0]
        used += 1
    if diffuse:
        return 1
    comptime if KT:
        copy_words(terms, lt, nt)
    res[0] = tree_sum(lt, nt)
    res[1] = Float32(used)
    return 0


@always_inline
def _clamp(x: Float32) -> Float32:
    if x > UC_THETA_MAX:
        return UC_THETA_MAX
    if x < -UC_THETA_MAX:
        return -UC_THETA_MAX
    return x


@always_inline
def _objective[W: Int](
    flags: Int, period: Int, nt: Int, n: Int, nb: Int, y: SP, lt: SP, ws: SP, theta: SP, scale: Float32,
    var_out: SP, res: SP,
) -> Float32:
    """-llf at theta (+inf when the likelihood fails: PINNED)."""
    return _objective_body[W, False](flags, period, nt, n, nb, y, lt, ws, theta, scale, var_out, res, lt)


@always_inline
def _objective_body[W: Int, KT: Bool](
    flags: Int, period: Int, nt: Int, n: Int, nb: Int, y: SP, lt: SP, ws: SP, theta: SP, scale: Float32,
    var_out: SP, res: SP, terms: SP,
) -> Float32:
    """`_objective`'s one body; KT copies the likelihood's terms to `terms` (`_uc_loglik_body`)."""
    _uc_vars(flags, period, n, theta, scale, wmat(ws, nb, W_UQ), wmat(ws, nb, W_UV), var_out)
    if _uc_loglik_body[W, KT](nt, n, nb, y, lt, ws, res, terms) != 0:
        return UC_FAIL
    return -res[0]


@always_inline
def _row_set(dst: SP, src: SP, k: Int):
    for j in range(k):
        dst[j] = src[j]


@always_inline
def _uc_observe[W: Int](v: SP, n: Int, xs: SP) -> Float32:
    """The predicted observation h' x + d of the state at xs (h at v, the zero observation offset d at v + 2 n + 1,
    `_uc_static`'s layout): the filter's own form of it (statespace/kalman.mojo `_kf_filter_body`'s innovation,
    sadd(tdot(h, x), d)), so a prediction is the word the filter subtracted from the observation."""
    return sadd(tdot[W](v, 1, xs, 1, n), sload(v + 2 * n + 1, 0))


@always_inline
def uc_forecast_one[W: Int](b: Int, steps: Int, n: Int, nb: Int, flags: Int, period: Int, xs: SP, dst: SP,
                            ws: SP) -> Int32:
    """THE OUT-OF-SAMPLE FORECASTS of series b (statsmodels' UnobservedComponentsResults.forecast and the part of
    predict past the sample): from its last filtered state (xs + b n: the smoothed state at the last step, which the
    smoother leaves as the filter wrote it), `steps` predictions of the state by the transition (the filter's own
    predict step, x <- F x + 0) and of the observation (`_uc_observe`), to dst + b steps. The irregular-only model's
    state does nothing (design 0): every forecast is 0, as statsmodels'. Returns 0."""
    var o = dst + b * steps
    if (flags & SS_UC_LEVEL) == 0:
        for s in range(steps):  # the steps ahead of the irregular-only model (design 0)
            o[s] = Float32(0.0)
        return Int32(0)
    var f = wmat(ws, nb, W_UF)
    var v = wmat(ws, nb, W_UV)
    _uc_static(flags, period, n, f, v)
    var bo = v + n + 1
    var xf = wvec(ws, nb, V_XF)
    var xp = wvec(ws, nb, V_XP)
    copy_words(xf, xs + b * n, n)
    for s in range(steps):  # the steps ahead (serial by nature: each reads the previous state)
        for i in range(n):
            xp[i] = sadd(tdot[W](f + i * n, 1, xf, 1, n), sload(bo, i))
        o[s] = _uc_observe[W](v, n, xp)
        copy_words(xf, xp, n)
    return Int32(0)


@always_inline
def uc_fit_one[W: Int](
    b: Int, nt: Int, n: Int, nb: Int, flags: Int, period: Int, maxiter: Int, x: SP, start: SP, has_start: Int,
    smean: SP, scov: SP, pm: SP, pc: SP, llt: SP, out_mean: SP, out_cov: SP, extra: SP, out_pred: SP, keep_pred: Int,
    ws: SP, xmask: Int, x_innov: SP, x_scov: SP, x_gain: SP, x_pmean: SP, x_pcov: SP, x_llt: SP, keep_llt: Int,
    x_sdist: SP, keep_sdist: Int,
) -> Int32:
    """Fit series b (module docstring). Writes extra (k + UC_EXTRA words: the variances, llf, aic, bic, nobs used,
    iterations, converged), the smoothed states (n, nt) to out_mean and covariances (n, n, nt) to out_cov, through
    the scratch smean (nt, n), scov (nt, n, n), pm, pc and the terms row llt; with keep_pred, the one-step-ahead
    predictions of the observations (nt) to out_pred + b nt (statsmodels' in-sample predict: the predicted
    observation of each step's predicted state, read from the filter's predicted means before the smoother).
    THE INTERMEDIATE RESULTS (task T10), each only when asked: xmask (statespace/request.mojo SS_X_*) the smoother's
    filter's innovations, their covariances, statsmodels' gain and predicted states, in statsmodels' layout (time
    last: statespace/kalman.mojo `xo`, tmajor 0); keep_llt the exact diffuse likelihood's terms at the fitted
    variances (nt words to x_llt + b nt, their tree sum llf); keep_sdist the smoothed state disturbances
    (`_uc_disturbance_put`). Returns 0, or the status word (SS_ST_UC_FAILED when no variances give a likelihood; the
    smoother's refusal)."""
    if (flags & SS_UC_LEVEL) == 0:
        # (2026-12-15) statsmodels' default model, the irregular component alone: one flag test per series fit
        return _uc_irregular_one[W](b, nt, n, nb, x, smean, scov, pm, pc, llt, out_mean, out_cov, extra, out_pred,
                                    keep_pred, ws, xmask, x_innov, x_scov, x_gain, x_pmean, x_pcov, x_llt, keep_llt)
    var k = uc_params(flags, period)
    var y = x + b * nt
    var lt = llt + b * nt
    var f = wmat(ws, nb, W_UF)
    var v = wmat(ws, nb, W_UV)
    _uc_static(flags, period, n, f, v)
    if gj_inverse[W](f, n, wmat(ws, nb, W_AUG), wmat(ws, nb, W_LP)) != 0:
        return ss_status(SS_ST_UC_FAILED, 0)
    # the scale: the variance of the observed first differences, two tree sums over the terms row (PINNED)
    var nd = 0
    for t in range(1, nt):
        if not is_missing(y[t]) and not is_missing(y[t - 1]):
            lt[nd] = ssub(sload(y, t), sload(y, t - 1))
            nd += 1
    var scale = Float32(1.0)
    if nd >= 2:
        var mean_d = sdiv(tree_sum(lt, nd), Float32(nd))
        nd = 0
        for t in range(1, nt):
            if not is_missing(y[t]) and not is_missing(y[t - 1]):
                var dd = ssub(ssub(sload(y, t), sload(y, t - 1)), mean_d)
                lt[nd] = smul(dd, dd)
                nd += 1
        var var_d = sdiv(tree_sum(lt, nd), Float32(nd - 1))
        if var_d > Float32(0.0):
            scale = var_d
    # the simplex: rows of k words, then the k + 1 objective words, then the centroid and three trial points
    var nm = wsig(ws, nb, 0)
    var fv = nm + (k + 1) * k
    var cen = fv + (k + 1)
    var xr = cen + k
    var xe = xr + k
    var xc = xe + k
    var tmpv = xc + k
    var res = tmpv + k
    var var_out = res + 2
    var inv_k = sdiv(Float32(1.0), Float32(k))
    var wk = var_out + k  # k words of 1 / k (the centroid's weights)
    for j in range(k):
        wk[j] = inv_k
    for j in range(k):
        var t0 = slog(sdiv(sload(start, j), scale)) if has_start != 0 else slog(inv_k)
        nm[j] = _clamp(t0)
    for i in range(1, k + 1):
        for j in range(k):
            nm[i * k + j] = _clamp(sadd(nm[j], Float32(0.5) if j == i - 1 else Float32(0.0)))
    for i in range(k + 1):
        fv[i] = _objective[W](flags, period, nt, n, nb, y, lt, ws, nm + i * k, scale, var_out, res)
    var it = 0
    var converged = False
    while it < maxiter:  # the optimizer's iterations (serial by nature)
        # stable insertion sort of the vertices by their objective words (ties keep index order: PINNED)
        for i in range(1, k + 1):
            var j = i
            while j > 0 and fv[j] < fv[j - 1]:
                var tf = fv[j]
                fv[j] = fv[j - 1]
                fv[j - 1] = tf
                _row_set(tmpv, nm + j * k, k)
                _row_set(nm + j * k, nm + (j - 1) * k, k)
                _row_set(nm + (j - 1) * k, tmpv, k)
                j -= 1
        var spread_ok = True
        for i in range(1, k + 1):
            for j in range(k):
                if abs(ssub(nm[i * k + j], nm[j])) > Float32(1.0e-5):
                    spread_ok = False
        var fbest = fv[0]
        var fworst = fv[k]
        if spread_ok and ssub(fworst, fbest) <= smul(Float32(1.0e-6), sadd(abs(fbest), Float32(1.0))):
            converged = True
            break
        it += 1
        for j in range(k):
            cen[j] = tdot[8](wk, 1, nm + j, k, k)
        for j in range(k):
            xr[j] = _clamp(sadd(cen[j], ssub(cen[j], nm[k * k + j])))
        var fr = _objective[W](flags, period, nt, n, nb, y, lt, ws, xr, scale, var_out, res)
        if fr < fv[0]:
            for j in range(k):
                xe[j] = _clamp(sadd(cen[j], smul(Float32(2.0), ssub(xr[j], cen[j]))))
            var fe = _objective[W](flags, period, nt, n, nb, y, lt, ws, xe, scale, var_out, res)
            if fe < fr:
                _row_set(nm + k * k, xe, k)
                fv[k] = fe
            else:
                _row_set(nm + k * k, xr, k)
                fv[k] = fr
            continue
        if fr < fv[k - 1]:
            _row_set(nm + k * k, xr, k)
            fv[k] = fr
            continue
        var shrink = False
        if fr < fv[k]:
            for j in range(k):
                xc[j] = _clamp(sadd(cen[j], smul(Float32(0.5), ssub(xr[j], cen[j]))))
            var fc = _objective[W](flags, period, nt, n, nb, y, lt, ws, xc, scale, var_out, res)
            if fc <= fr:
                _row_set(nm + k * k, xc, k)
                fv[k] = fc
            else:
                shrink = True
        else:
            for j in range(k):
                xc[j] = _clamp(sadd(cen[j], smul(Float32(0.5), ssub(nm[k * k + j], cen[j]))))
            var fc = _objective[W](flags, period, nt, n, nb, y, lt, ws, xc, scale, var_out, res)
            if fc < fv[k]:
                _row_set(nm + k * k, xc, k)
                fv[k] = fc
            else:
                shrink = True
        if shrink:
            for i in range(1, k + 1):
                for j in range(k):
                    nm[i * k + j] = sadd(nm[j], smul(Float32(0.5), ssub(nm[i * k + j], nm[j])))
                fv[i] = _objective[W](flags, period, nt, n, nb, y, lt, ws, nm + i * k, scale, var_out, res)
    # the best vertex (the simplex is unsorted after the last move: take the least word, ties to the lower index)
    var best = 0
    for i in range(1, k + 1):
        if fv[i] < fv[best]:
            best = i
    var fbest: Float32
    if keep_llt != 0:
        # statsmodels' llf_obs asked: the best vertex's evaluation (the one llf comes from) keeps its terms
        fbest = _objective_body[W, True](flags, period, nt, n, nb, y, lt, ws, nm + best * k, scale, var_out, res,
                                         x_llt + b * nt)
    else:
        fbest = _objective[W](flags, period, nt, n, nb, y, lt, ws, nm + best * k, scale, var_out, res)
    if fbest == UC_FAIL:
        return ss_status(SS_ST_UC_FAILED, 0)
    var ex = extra + b * (k + UC_EXTRA)
    for j in range(k):
        ex[j] = var_out[j]
    var llf = res[0]
    var used = res[1]
    ex[k] = llf
    ex[k + 1] = sadd(smul(Float32(-2.0), llf), smul(Float32(2.0), Float32(k)))
    ex[k + 2] = sadd(smul(Float32(-2.0), llf), smul(Float32(k), slog(used)))
    ex[k + 3] = used
    ex[k + 4] = Float32(it)
    ex[k + 5] = Float32(1.0) if converged else Float32(0.0)
    # the smoother at the fitted variances, from the approximate diffuse prior
    var p0 = wmat(ws, nb, W_UP0)
    for i in range(n * n):
        p0[i] = Float32(0.0)
    var big = smul(UC_DIFFUSE, scale)
    for i in range(n):
        p0[i * n + i] = big
    var q = wmat(ws, nb, W_UQ)
    # (the asked intermediate results come from this filter, statsmodels' approximate diffuse one, in its layout)
    var st = kf_filter_one[W](
        b, nt, n, 1, nb, x, f, 0, v, 0, q, 0, v + n, 0, v + n + 1, 0, v + 2 * n + 1, 0, v + 2 * n + 2, 0, p0, 0,
        smean, 1, scov, 1, pm, pc, 1, llt, ws, xmask, x_innov, x_scov, x_gain, x_pmean, x_pcov, 0,
    )
    if st != Int32(0):
        return st
    if keep_pred != 0:
        # the one-step-ahead predictions: the filter's predicted means (pm, B x T x n; the smoother below reads them
        # and writes none) through the observation. One dot per step
        var pmb = pm + b * nt * n
        var pr = out_pred + b * nt
        for t in range(nt):  # the steps' predicted observations (independent: one dot each)
            pr[t] = _uc_observe[W](v, n, pmb + t * n)
    st = kf_smooth_one[W](b, nt, n, nb, f, 0, q, 0, smean, scov, pm, pc, ws)
    if st != Int32(0):
        return st
    var sm = smean + b * nt * n
    var sc = scov + b * nt * n * n
    if keep_sdist != 0:
        # statsmodels' smoothed_state_disturbance from the smoothed means (F at f, the zero offsets at v + n + 1)
        _uc_disturbance_put[W](b, nt, n, flags, period, f, v + n + 1, sm, x_sdist)
    var om = out_mean + b * n * nt
    var oc = out_cov + b * n * n * nt
    for t in range(nt):
        for i in range(n):
            om[i * nt + t] = sm[t * n + i]
            for j in range(n):
                oc[(i * n + j) * nt + t] = sc[(t * n + i) * n + j]
    return Int32(0)


@always_inline
def _uc_irregular_one[W: Int](
    b: Int, nt: Int, n: Int, nb: Int, x: SP, smean: SP, scov: SP, pm: SP, pc: SP, llt: SP, out_mean: SP,
    out_cov: SP, extra: SP, out_pred: SP, keep_pred: Int, ws: SP, xmask: Int, x_innov: SP, x_scov: SP, x_gain: SP,
    x_pmean: SP, x_pcov: SP, x_llt: SP, keep_llt: Int,
) -> Int32:
    """THE IRREGULAR-ONLY MODEL, y_t = e_t, e ~ N(0, s2_irregular): statsmodels' UnobservedComponents at its defaults
    (level, trend, seasonal off: "Specified model does not contain a stochastic element; irregular component added"),
    with its one state that does nothing (design 0, transition 0, no noise: "we can still estimate the model with just
    the irregular component, just need to have one state that does nothing"). Its likelihood needs no filter and its
    maximum is closed: s2 = the mean of y_t^2 over the observed steps (the point statsmodels' optimizer converges to);
    llf the sum of the observed steps' Gaussian terms, as a fixed tree; no burn (the state is never observed). The
    smoothed state is closed too (below). smean, scov, pm, pc are not used. Returns 0, or SS_ST_UC_FAILED when no step
    is observed or every observation is 0 (no positive variance)."""
    var y = x + b * nt
    var lt = llt + b * nt
    var m = 0
    for t in range(nt):  # the observed steps' squares, then one tree sum (serial by nature: a compaction)
        if not is_missing(y[t]):
            var z = sload(y, t)
            lt[m] = smul(z, z)
            m += 1
    if m == 0:
        return ss_status(SS_ST_UC_FAILED, 0)
    var s2 = sdiv(tree_sum(lt, m), Float32(m))
    if not (s2 > Float32(0.0)):
        return ss_status(SS_ST_UC_FAILED, 0)
    var log2pis2 = slog(smul(Float32(6.283185307179586), s2))
    for t in range(nt):  # each step's Gaussian term (0 for a missing one)
        lt[t] = Float32(0.0)
        if not is_missing(y[t]):
            var z = sload(y, t)
            lt[t] = smul(Float32(-0.5), sadd(log2pis2, sdiv(smul(z, z), s2)))
    if keep_llt != 0:
        copy_words(x_llt + b * nt, lt, nt)  # statsmodels' llf_obs (task T10), before the in-place tree sum
    var llf = tree_sum(lt, nt)
    var used = Float32(m)
    var ex = extra + b * (1 + UC_EXTRA)
    ex[0] = s2
    ex[1] = llf
    ex[2] = sadd(smul(Float32(-2.0), llf), Float32(2.0))
    ex[3] = sadd(smul(Float32(-2.0), llf), slog(used))
    ex[4] = used
    ex[5] = Float32(0.0)
    ex[6] = Float32(1.0)
    # the smoothed state that does nothing (n = 1): statsmodels' `_unused_state` is initialized KNOWN, mean 0 and
    # covariance 0 (structural.py `initialize_default`: "The state is then irrelevant and we can't put it as diffuse,
    # since then the filter will never leave the diffuse state": init.set(0, 'known', constant=[0])), and is never
    # observed (design 0) nor moved (transition 0, no noise), so its smoothed mean and covariance are 0 at every step.
    # (2026-12-15 audit: the first step's covariance was written as the approximate diffuse 1e6; statsmodels answers 0.)
    # Written as such: the RTS smoother would divide by the zero predicted covariance
    var om = out_mean + b * n * nt
    var oc = out_cov + b * n * n * nt
    for t in range(nt):  # the smoothed state's steps (one state)
        om[t] = Float32(0.0)
        oc[t] = Float32(0.0)
    if keep_pred != 0:
        # the one-step-ahead predictions: the state is never observed (design 0), so every prediction is 0, as
        # statsmodels' predict of this model
        var pr = out_pred + b * nt
        for t in range(nt):  # the steps' predictions
            pr[t] = Float32(0.0)
    if xmask != 0:
        # the intermediate results (task T10), statsmodels' filter of this model in its layout (n = m = 1, time last):
        # the known zero state predicts 0 at every step (design 0), so the innovation is the observation (NaN when
        # missing), its covariance s2_irregular (Z P Z' + H with Z = 0), the gain 0, the predicted state and its
        # covariance 0 (steps 0 .. nt). No smoothed disturbance: the model has no stochastic state (k_posdef 0)
        for t in range(nt):  # the steps (independent)
            if (xmask & SS_X_INNOV) != 0:
                x_innov[b * nt + t] = sload(y, t)
            if (xmask & SS_X_SCOV) != 0:
                x_scov[b * nt + t] = s2
            if (xmask & SS_X_GAIN) != 0:
                x_gain[b * nt + t] = Float32(0.0)
        if (xmask & SS_X_PRED) != 0:
            for t in range(nt + 1):  # the predicted steps 0 .. nt
                x_pmean[b * (nt + 1) + t] = Float32(0.0)
                x_pcov[b * (nt + 1) + t] = Float32(0.0)
    return Int32(0)
