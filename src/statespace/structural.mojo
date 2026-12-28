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

THE LIKELIHOOD (statsmodels' default one, `use_exact_diffuse=False`, at the limit of its diffuse prior's variance: the
burn's steps add nothing. With `use_exact_diffuse=True` statsmodels adds their -1/2 (log 2 pi + log F_inf), counts the
diffuse states among the parameters and every step in nobs_effective; that form is refused in words). The first steps run the information filter from zero information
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
|theta_i - theta_best| <= 1e-5, on the words; at most `maxiter` iterations. The other methods of statsmodels' fit
(`_uc_descend`: BFGS, L-BFGS, CG, Newton, Newton-CG; `_uc_powell`) minimise the same objective over the same theta from
the same start, in an instance of their own.

THE SMOOTHER. At the fitted variances the linear filter and the RTS smoother run over the whole series with an
approximate diffuse start (zero mean, covariance 1e6 x scale x I, statsmodels' default `use_exact_diffuse=False`
prior); the smoothed states and covariances are returned transposed to statsmodels' (k_states, nobs) layout.
"""
from statespace.arith import SP, sadd, ssub, smul, sdiv, slog, sexp, sload, is_missing, tdot, tree_sum
from statespace.mat import mirror_lower, copy_words, gj_inverse, mat_mul
from statespace.request import (
    ss_status, SS_ST_UC_FAILED, SS_UC_LEVEL, SS_UC_TREND, SS_UC_STOCH_LEVEL, SS_UC_STOCH_TREND,
    SS_UC_STOCH_SEASONAL, SS_UC_IRREGULAR, SS_X_INNOV, SS_X_SCOV, SS_X_GAIN, SS_X_PRED,
    SS_UCM_BFGS, SS_UCM_LBFGS, SS_UCM_CG, SS_UCM_NEWTON, SS_UCM_NCG, SS_UCM_POWELL, SS_UCP_SMOOTHED, SS_UCP_DYNAMIC,
    SS_UCP_DYNAMIC_FILTERED,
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
        var o = dst.unsafe_offset((b * kpd + row) * nt)
        for t in range(nt - 1):  # the steps (independent: one dot each)
            o[unsafe_offset=t] = ssub(sm[unsafe_offset=(t + 1) * n + si], sadd(tdot[W](f.unsafe_offset(si * n), 1, sm.unsafe_offset(t * n), 1, n), sload(bo, si)))
        if nt > 0:
            o[unsafe_offset=nt - 1] = Float32(0.0)
        row += 1


@always_inline
def _uc_static(flags: Int, period: Int, n: Int, f: SP, v: SP):
    """F and the fixed vectors (h, zero offsets, zero mean); r is set per evaluation."""
    var trend = (flags & SS_UC_TREND) != 0
    var s0 = 2 if trend else 1
    for i in range(n * n):
        f[unsafe_offset=i] = Float32(0.0)
    f[unsafe_offset=0] = Float32(1.0)
    if trend:
        f[unsafe_offset=1] = Float32(1.0)
        f[unsafe_offset=n + 1] = Float32(1.0)
    if period >= 2:
        for j in range(period - 1):
            f[unsafe_offset=s0 * n + s0 + j] = Float32(-1.0)
        for i in range(1, period - 1):
            f[unsafe_offset=(s0 + i) * n + s0 + i - 1] = Float32(1.0)
    for i in range(3 * n + 2):
        v[unsafe_offset=i] = Float32(0.0)
    v[unsafe_offset=0] = Float32(1.0)
    if period >= 2:
        v[unsafe_offset=s0] = Float32(1.0)


@always_inline
def _uc_set(flags: Int, period: Int, n: Int, variances: SP, q: SP, v: SP):
    """Q and r = s2_irregular (v[n]) of the k variances, in statsmodels' order (module docstring)."""
    var trend = (flags & SS_UC_TREND) != 0
    var s0 = 2 if trend else 1
    for i in range(n * n):
        q[unsafe_offset=i] = Float32(0.0)
    var at = 0
    v[unsafe_offset=n] = Float32(0.0)
    if (flags & SS_UC_IRREGULAR) != 0:
        v[unsafe_offset=n] = variances[unsafe_offset=at]
        at += 1
    if (flags & SS_UC_STOCH_LEVEL) != 0:
        q[unsafe_offset=0] = variances[unsafe_offset=at]
        at += 1
    if trend and (flags & SS_UC_STOCH_TREND) != 0:
        q[unsafe_offset=n + 1] = variances[unsafe_offset=at]
        at += 1
    if period >= 2 and (flags & SS_UC_STOCH_SEASONAL) != 0:
        q[unsafe_offset=s0 * n + s0] = variances[unsafe_offset=at]


@always_inline
def _uc_vars(flags: Int, period: Int, n: Int, theta: SP, scale: Float32, q: SP, v: SP, var_out: SP):
    """Q, r = s2_irregular (v[n]) and the k variances (var_out) of theta (module docstring)."""
    for j in range(uc_params(flags, period)):  # small-loop(the model's k variances)
        var_out[unsafe_offset=j] = smul(scale, sexp(theta[unsafe_offset=j]))
    _uc_set(flags, period, n, var_out, q, v)


@always_inline
def _uc_prior(n: Int, scale: Float32, p0: SP):
    """The filter's approximate diffuse prior covariance, 1e6 x scale x I (module docstring)."""
    for i in range(n * n):
        p0[unsafe_offset=i] = Float32(0.0)
    var big = smul(UC_DIFFUSE, scale)
    for i in range(n):
        p0[unsafe_offset=i * n + i] = big


@always_inline
def _uc_scale(y: SP, nt: Int, lt: SP) -> Float32:
    """The scale of the series y: the variance of its observed first differences, two tree sums over the terms row lt
    (PINNED); 1 for a constant series or fewer than two differences."""
    var nd = 0
    for t in range(1, nt):
        if not is_missing(y[unsafe_offset=t]) and not is_missing(y[unsafe_offset=t - 1]):
            lt[unsafe_offset=nd] = ssub(sload(y, t), sload(y, t - 1))
            nd += 1
    var scale = Float32(1.0)
    if nd >= 2:
        var mean_d = sdiv(tree_sum(lt, nd), Float32(nd))
        nd = 0
        for t in range(1, nt):
            if not is_missing(y[unsafe_offset=t]) and not is_missing(y[unsafe_offset=t - 1]):
                var dd = ssub(ssub(sload(y, t), sload(y, t - 1)), mean_d)
                lt[unsafe_offset=nd] = smul(dd, dd)
                nd += 1
        var var_d = sdiv(tree_sum(lt, nd), Float32(nd - 1))
        if var_d > Float32(0.0):
            scale = var_d
    return scale


@always_inline
def uc_loglik[W: Int](nt: Int, n: Int, nb: Int, y: SP, lt: SP, ws: SP, res: SP) -> Int:
    """The exact diffuse log-likelihood of the series y (nt words) at the model in ws (F, Q, h, r; F^{-1} in W_LP):
    res[0] = llf, res[1] = the steps after the burn, missing ones too. Returns 0, or 1 when the filter refuses or the series never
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
    var r = v[unsafe_offset=n]
    var bo = v.unsafe_offset(n).unsafe_offset(1)
    var dof = v.unsafe_offset(2 * n).unsafe_offset(1)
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
        yf[unsafe_offset=i] = Float32(0.0)
    for i in range(n):
        vyf[unsafe_offset=i] = Float32(0.0)
    for t in range(nt):  # the recursion over time (serial by nature)
        var z = y[unsafe_offset=t]
        lt[unsafe_offset=t] = Float32(0.0)
        if diffuse:
            if t == 0:
                for i in range(n * n):
                    yp[unsafe_offset=i] = Float32(0.0)
                for i in range(n):
                    vyp[unsafe_offset=i] = Float32(0.0)
            else:
                mat_mul[W](yf, finv, t1, n, n, n)
                for i in range(n):
                    for j in range(i + 1):
                        mm[unsafe_offset=i * n + j] = tdot[W](finv.unsafe_offset(i), n, t1.unsafe_offset(j), n, n)
                mirror_lower(mm, n)
                for i in range(n):
                    for j in range(n):
                        var one = Float32(1.0) if i == j else Float32(0.0)
                        a2[unsafe_offset=i * n + j] = sadd(one, tdot[W](mm.unsafe_offset(i * n), 1, q.unsafe_offset(j), n, n))
                if gj_inverse[W](a2, n, aug, g) != 0:
                    return 1
                for i in range(n):
                    for j in range(i + 1):
                        yp[unsafe_offset=i * n + j] = tdot[W](g.unsafe_offset(i * n), 1, mm.unsafe_offset(j), n, n)
                mirror_lower(yp, n)
                for i in range(n):
                    u[unsafe_offset=i] = tdot[W](finv.unsafe_offset(i), n, vyf, 1, n)
                for i in range(n):
                    vyp[unsafe_offset=i] = tdot[W](g.unsafe_offset(i * n), 1, u, 1, n)
            if is_missing(z):
                copy_words(yf, yp, n * n)
                copy_words(vyf, vyp, n)
            else:
                seen += 1
                var zf = sload(y, t)
                for i in range(n):
                    var hi = sdiv(h[unsafe_offset=i], r)
                    for j in range(i + 1):
                        yf[unsafe_offset=i * n + j] = sadd(yp[unsafe_offset=i * n + j], smul(hi, h[unsafe_offset=j]))
                    vyf[unsafe_offset=i] = sadd(vyp[unsafe_offset=i], smul(hi, zf))
                mirror_lower(yf, n)
            if seen >= n and gj_inverse[W](yf, n, aug, pf) == 0:
                mirror_lower(pf, n)
                for i in range(n):
                    xf[unsafe_offset=i] = tdot[W](pf.unsafe_offset(i * n), 1, vyf, 1, n)
                diffuse = False
            continue
        kf_predict[W](n, nb, f, q, bo, xf, pf, xp, pp, ws)
        used += 1  # a missing step too: statsmodels' nobs_effective is nobs less the burn
        if is_missing(z):
            copy_words(xf, xp, n)
            copy_words(pf, pp, n * n)
            continue
        if kf_update[W](n, 1, nb, y.unsafe_offset(t), h, v.unsafe_offset(n), dof, xp, pp, xf, pf, ws) != 0:
            return 1
        var term = wvec(ws, nb, V_T1)
        lt[unsafe_offset=t] = term[unsafe_offset=0]
    if diffuse:
        return 1
    comptime if KT:
        copy_words(terms, lt, nt)
    res[unsafe_offset=0] = tree_sum(lt, nt)
    res[unsafe_offset=1] = Float32(used)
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
    return -res[unsafe_offset=0]


@always_inline
def _row_set(dst: SP, src: SP, k: Int):
    for j in range(k):
        dst[unsafe_offset=j] = src[unsafe_offset=j]


@always_inline
def _uc_observe[W: Int](v: SP, n: Int, xs: SP) -> Float32:
    """The predicted observation h' x + d of the state at xs (h at v, the zero observation offset d at v + 2 n + 1,
    `_uc_static`'s layout): the filter's own form of it (statespace/kalman.mojo `_kf_filter_body`'s innovation,
    sadd(tdot(h, x), d)), so a prediction is the word the filter subtracted from the observation."""
    return sadd(tdot[W](v, 1, xs, 1, n), sload(v.unsafe_offset(2 * n).unsafe_offset(1), 0))


@always_inline
def uc_forecast_one[W: Int](b: Int, steps: Int, n: Int, nb: Int, flags: Int, period: Int, xs: SP, dst: SP,
                            ws: SP) -> Int32:
    """THE OUT-OF-SAMPLE FORECASTS of series b (statsmodels' UnobservedComponentsResults.forecast and the part of
    predict past the sample): from its last filtered state (xs + b n: the smoothed state at the last step, which the
    smoother leaves as the filter wrote it), `steps` predictions of the state by the transition (the filter's own
    predict step, x <- F x + 0) and of the observation (`_uc_observe`), to dst + b steps. The irregular-only model's
    state does nothing (design 0): every forecast is 0, as statsmodels'. Returns 0."""
    var o = dst.unsafe_offset(b * steps)
    if (flags & SS_UC_LEVEL) == 0:
        for s in range(steps):  # the steps ahead of the irregular-only model (design 0)
            o[unsafe_offset=s] = Float32(0.0)
        return Int32(0)
    var f = wmat(ws, nb, W_UF)
    var v = wmat(ws, nb, W_UV)
    _uc_static(flags, period, n, f, v)
    var bo = v.unsafe_offset(n).unsafe_offset(1)
    var xf = wvec(ws, nb, V_XF)
    var xp = wvec(ws, nb, V_XP)
    copy_words(xf, xs.unsafe_offset(b * n), n)
    for s in range(steps):  # the steps ahead (serial by nature: each reads the previous state)
        for i in range(n):
            xp[unsafe_offset=i] = sadd(tdot[W](f.unsafe_offset(i * n), 1, xf, 1, n), sload(bo, i))
        o[unsafe_offset=s] = _uc_observe[W](v, n, xp)
        copy_words(xf, xp, n)
    return Int32(0)


@always_inline
def uc_predict_one[W: Int](
    b: Int, nt: Int, n: Int, nb: Int, flags: Int, period: Int, x: SP, variances: SP, info: Int, d: Int, span: Int,
    smean: SP, scov: SP, pm: SP, pc: SP, llt: SP, dst: SP, ws: SP,
) -> Int32:
    """THE PREDICTIONS of series b at the fitted variances (b's k words of `variances`) of the steps 0 .. span - 1, to
    dst + b span: the fit's own filter again over the series (its prior, its scale), then by `info`
    (statespace/request.mojo SS_UCP_*): the observation of the FILTERED state, of the SMOOTHED state, or, DYNAMIC from
    step d < min(nt, span), the one-step-ahead predictions of the steps before d (DYNAMIC_FILTERED: their filtered
    states' observations), then the predictions of the predicted state of d by the transition alone (statsmodels'
    `dynamic`: the observations from d on are not used). The steps from nt on
    continue by the transition from the last state each form holds. The irregular-only model's design is 0, so every
    prediction is. Returns 0, or the filter's or smoother's status word."""
    var o = dst.unsafe_offset(b * span)
    if (flags & SS_UC_LEVEL) == 0:
        for t in range(span):
            o[unsafe_offset=t] = Float32(0.0)
        return Int32(0)
    var f = wmat(ws, nb, W_UF)
    var v = wmat(ws, nb, W_UV)
    var q = wmat(ws, nb, W_UQ)
    var p0 = wmat(ws, nb, W_UP0)
    var bo = v.unsafe_offset(n).unsafe_offset(1)
    _uc_static(flags, period, n, f, v)
    _uc_set(flags, period, n, variances.unsafe_offset(b * uc_params(flags, period)), q, v)
    _uc_prior(n, _uc_scale(x.unsafe_offset(b * nt), nt, llt.unsafe_offset(b * nt)), p0)
    var st = kf_filter_one[W](
        b, nt, n, 1, nb, x, f, 0, v, 0, q, 0, v.unsafe_offset(n), 0, bo, 0, v.unsafe_offset(2 * n).unsafe_offset(1), 0,
        v.unsafe_offset(2 * n).unsafe_offset(2), 0, p0, 0, smean, 1, scov, 1, pm, pc, 1, llt, ws, 0, dst, dst, dst,
        dst, dst, 0,
    )
    if st != Int32(0):
        return st
    var pmb = pm.unsafe_offset(b * nt * n)
    var smb = smean.unsafe_offset(b * nt * n)
    var inside = min(nt, span)
    var at = nt
    var last = smb.unsafe_offset((nt - 1) * n)
    var held = smb
    if info == SS_UCP_DYNAMIC or info == SS_UCP_DYNAMIC_FILTERED:
        inside = d
        at = d + 1
        last = pmb.unsafe_offset(d * n)
        o[unsafe_offset=d] = _uc_observe[W](v, n, last)
        if info == SS_UCP_DYNAMIC:
            held = pmb
    elif info == SS_UCP_SMOOTHED:
        st = kf_smooth_one[W](b, nt, n, nb, f, 0, q, 0, smean, scov, pm, pc, ws)
        if st != Int32(0):
            return st
    for t in range(inside):  # the steps' observations of the states held (independent: one dot each)
        o[unsafe_offset=t] = _uc_observe[W](v, n, held.unsafe_offset(t * n))
    var xf = wvec(ws, nb, V_XF)
    var xp = wvec(ws, nb, V_XP)
    copy_words(xf, last, n)
    for t in range(at, span):  # the steps by the transition alone (serial by nature: each reads the previous state)
        for i in range(n):
            xp[unsafe_offset=i] = sadd(tdot[W](f.unsafe_offset(i * n), 1, xf, 1, n), sload(bo, i))
        o[unsafe_offset=t] = _uc_observe[W](v, n, xp)
        copy_words(xf, xp, n)
    return Int32(0)


# THE OTHER OPTIMIZERS (statsmodels' `method`), over the same theta and the same objective as Nelder-Mead. The gradient is
# the central difference of the objective at theta +- UC_GRAD_STEP and the Hessian its second difference at +- UC_HESS_STEP
# (both exact binary fractions, wide enough that the float32 likelihood's rounding does not lead the difference). Every
# evaluation of one kind is one place in a loop, so the kernel holds the likelihood's body a few times, not once a step.
comptime UC_GRAD_STEP = Float32(0.03125)
comptime UC_HESS_STEP = Float32(0.125)
#: the pairs L-BFGS keeps (the models have at most four parameters)
comptime UC_LBFGS_PAIRS = 5
#: an iteration that lowers the objective by at most UC_FLAT (|f| + 1) is the last (Nelder-Mead's own objective test)
comptime UC_FLAT = Float32(1.0e-6)


@always_inline
def _kdot(a: SP, b: SP, k: Int) -> Float32:
    """The dot product of two parameter vectors (k <= 4 words, in order)."""
    var s = Float32(0.0)
    for j in range(k):
        s = sadd(s, smul(a[unsafe_offset=j], b[unsafe_offset=j]))
    return s


@always_inline
def _uc_newton_step(h: SP, g: SP, k: Int, w: SP, d: SP, by_cg: Bool):
    """d solving H d = -g for the k x k Hessian h: Gaussian elimination in place, or (Newton-CG) conjugate gradients
    from 0, which stop at a direction of no positive curvature. w is 3 k words."""
    if not by_cg:
        for j in range(k):
            d[unsafe_offset=j] = -g[unsafe_offset=j]
        for c in range(k):
            var piv = h[unsafe_offset=c * k + c]
            if not (piv > Float32(0.0)):
                # not a minimum's curvature: the steepest descent
                for j in range(k):
                    d[unsafe_offset=j] = -g[unsafe_offset=j]
                return
            for i in range(c + 1, k):
                var m = sdiv(h[unsafe_offset=i * k + c], piv)
                for j in range(c, k):
                    h[unsafe_offset=i * k + j] = ssub(h[unsafe_offset=i * k + j], smul(m, h[unsafe_offset=c * k + j]))
                d[unsafe_offset=i] = ssub(d[unsafe_offset=i], smul(m, d[unsafe_offset=c]))
        for back in range(k):
            var i = k - 1 - back
            var s = d[unsafe_offset=i]
            for j in range(i + 1, k):
                s = ssub(s, smul(h[unsafe_offset=i * k + j], d[unsafe_offset=j]))
            d[unsafe_offset=i] = sdiv(s, h[unsafe_offset=i * k + i])
        return
    var r = w
    var p = w.unsafe_offset(k)
    var hp = p.unsafe_offset(k)
    for j in range(k):
        d[unsafe_offset=j] = Float32(0.0)
        r[unsafe_offset=j] = g[unsafe_offset=j]
        p[unsafe_offset=j] = -g[unsafe_offset=j]
    var rr = _kdot(r, r, k)
    for step in range(k):  # the conjugate directions, at most k
        for i in range(k):
            hp[unsafe_offset=i] = _kdot(h.unsafe_offset(i * k), p, k)
        var curve = _kdot(p, hp, k)
        if not (curve > Float32(0.0)):
            if step == 0:
                _row_set(d, p, k)
            return
        var a = sdiv(rr, curve)
        for j in range(k):
            d[unsafe_offset=j] = sadd(d[unsafe_offset=j], smul(a, p[unsafe_offset=j]))
            r[unsafe_offset=j] = sadd(r[unsafe_offset=j], smul(a, hp[unsafe_offset=j]))
        var rn = _kdot(r, r, k)
        if not (rn > Float32(0.0)):
            return
        var beta = sdiv(rn, rr)
        rr = rn
        for j in range(k):
            p[unsafe_offset=j] = ssub(smul(beta, p[unsafe_offset=j]), r[unsafe_offset=j])


@always_inline
def _uc_descend[W: Int](
    method: Int, flags: Int, period: Int, nt: Int, n: Int, nb: Int, y: SP, lt: SP, ws: SP, scale: Float32,
    maxiter: Int, k: Int, th: SP, w: SP, var_out: SP, res: SP,
) -> Tuple[Int, Bool]:
    """Minimise the objective from th, in place, by a method of the gradient (statespace/request.mojo SS_UCM_*): BFGS
    (the inverse Hessian's update), L-BFGS (the two loops over the kept pairs), CG (Polak-Ribiere, restarted when its
    coefficient is negative), Newton and Newton-CG (the second differences' Hessian). Each iteration's step is the
    direction's, halved until the objective falls enough (Armijo, 1e-4); a direction without a scale (the first, and
    CG's) starts at a largest change of 1, doubles while the objective falls and then tries the parabola's least point,
    which conjugate directions need (a halved step alone can stop short of the maximum). Stops when an iteration lowers the
    objective by at most 1e-6 (|f| + 1), when no step along the steepest descent lowers it, or after maxiter
    iterations. w is 5 k + k^2 + (2 k + 1) UC_LBFGS_PAIRS words. Returns (iterations, stopped before maxiter)."""
    var g = w
    var go = g.unsafe_offset(k)
    var to = go.unsafe_offset(k)
    var d = to.unsafe_offset(k)
    var tr = d.unsafe_offset(k)
    var h = tr.unsafe_offset(k)
    var ps = h.unsafe_offset(k * k)
    var py = ps.unsafe_offset(UC_LBFGS_PAIRS * k)
    var al = py.unsafe_offset(UC_LBFGS_PAIRS * k)
    var pairs = 0
    var head = 0
    var fresh = True  # the next direction is the steepest descent
    var it = 0
    var f = UC_FAIL
    while True:  # the optimizer's iterations (serial by nature)
        for e in range(2 * k + 1):  # the objective at th, then its central differences
            _row_set(tr, th, k)
            var j = (e - 1) // 2 if e > 0 else 0
            var forward = e % 2 == 1
            if e > 0:
                tr[unsafe_offset=j] = sadd(th[unsafe_offset=j], UC_GRAD_STEP if forward else -UC_GRAD_STEP)
            var fe = _objective[W](flags, period, nt, n, nb, y, lt, ws, tr, scale, var_out, res)
            if e == 0:
                f = fe
            elif forward:
                g[unsafe_offset=j] = fe
            elif fe == UC_FAIL or g[unsafe_offset=j] == UC_FAIL:
                g[unsafe_offset=j] = Float32(0.0)
            else:
                g[unsafe_offset=j] = sdiv(ssub(g[unsafe_offset=j], fe), Float32(2.0) * UC_GRAD_STEP)
        if f == UC_FAIL or it >= maxiter:
            return (it, False)
        # the last step's pair: s = th - to, y = g - go
        var beta = Float32(0.0)
        if it > 0 and (method == SS_UCM_BFGS or method == SS_UCM_LBFGS):
            var s = ps.unsafe_offset(head * k)
            var u = py.unsafe_offset(head * k)
            for j in range(k):
                s[unsafe_offset=j] = ssub(th[unsafe_offset=j], to[unsafe_offset=j])
                u[unsafe_offset=j] = ssub(g[unsafe_offset=j], go[unsafe_offset=j])
            var sy = _kdot(s, u, k)
            if sy > Float32(0.0):
                if method == SS_UCM_LBFGS:
                    head = (head + 1) % UC_LBFGS_PAIRS
                    pairs = min(pairs + 1, UC_LBFGS_PAIRS)
                else:
                    if fresh:
                        # the first update scales the identity by s'y / y'y
                        var gam = sdiv(sy, _kdot(u, u, k))
                        for i in range(k):
                            for j in range(k):
                                h[unsafe_offset=i * k + j] = gam if i == j else Float32(0.0)
                    # H <- (I - s y' / sy) H (I - y s' / sy) + s s' / sy
                    for i in range(k):
                        tr[unsafe_offset=i] = _kdot(h.unsafe_offset(i * k), u, k)
                    var yhy = _kdot(u, tr, k)
                    var c = sdiv(sadd(Float32(1.0), sdiv(yhy, sy)), sy)
                    for i in range(k):
                        for j in range(k):
                            var cross = sadd(smul(tr[unsafe_offset=i], s[unsafe_offset=j]), smul(s[unsafe_offset=i], tr[unsafe_offset=j]))
                            h[unsafe_offset=i * k + j] = ssub(
                                sadd(h[unsafe_offset=i * k + j], smul(c, smul(s[unsafe_offset=i], s[unsafe_offset=j]))), sdiv(cross, sy))
                fresh = False
        elif it > 0 and method == SS_UCM_CG and not fresh:
            var gg = _kdot(go, go, k)
            if gg > Float32(0.0):
                beta = sdiv(ssub(_kdot(g, g, k), _kdot(g, go, k)), gg)
            if not (beta > Float32(0.0)):
                beta = Float32(0.0)
        # the direction
        if method == SS_UCM_NEWTON or method == SS_UCM_NCG:
            for i in range(k):
                for j in range(i + 1):
                    var acc = Float32(0.0)
                    for corner in range(4):  # f(++) - f(+-) - f(-+) + f(--)
                        _row_set(tr, th, k)
                        tr[unsafe_offset=i] = sadd(tr[unsafe_offset=i], UC_HESS_STEP if corner < 2 else -UC_HESS_STEP)
                        tr[unsafe_offset=j] = sadd(tr[unsafe_offset=j], UC_HESS_STEP if corner % 2 == 0 else -UC_HESS_STEP)
                        var fc = _objective[W](flags, period, nt, n, nb, y, lt, ws, tr, scale, var_out, res)
                        if fc == UC_FAIL:
                            fc = f
                        acc = sadd(acc, ssub(fc, f) if corner == 0 or corner == 3 else ssub(f, fc))
                    var second = sdiv(acc, Float32(4.0) * UC_HESS_STEP * UC_HESS_STEP)
                    h[unsafe_offset=i * k + j] = second
                    h[unsafe_offset=j * k + i] = second
            _uc_newton_step(h, g, k, ps, d, method == SS_UCM_NCG)
            fresh = False
        elif fresh:
            for j in range(k):
                d[unsafe_offset=j] = -g[unsafe_offset=j]
        elif method == SS_UCM_CG:
            for j in range(k):
                d[unsafe_offset=j] = ssub(smul(beta, d[unsafe_offset=j]), g[unsafe_offset=j])
        elif method == SS_UCM_LBFGS:
            _row_set(d, g, k)
            for back in range(pairs):  # the newest pair first
                var at = (head - 1 - back + UC_LBFGS_PAIRS) % UC_LBFGS_PAIRS
                var s = ps.unsafe_offset(at * k)
                var u = py.unsafe_offset(at * k)
                var a = sdiv(_kdot(s, d, k), _kdot(s, u, k))
                al[unsafe_offset=at] = a
                for j in range(k):
                    d[unsafe_offset=j] = ssub(d[unsafe_offset=j], smul(a, u[unsafe_offset=j]))
            var newest = (head - 1 + UC_LBFGS_PAIRS) % UC_LBFGS_PAIRS
            var un = py.unsafe_offset(newest * k)
            var gam = sdiv(_kdot(ps.unsafe_offset(newest * k), un, k), _kdot(un, un, k))
            for j in range(k):
                d[unsafe_offset=j] = smul(gam, d[unsafe_offset=j])
            for forth in range(pairs):  # the oldest pair first
                var at = (head - pairs + forth + UC_LBFGS_PAIRS) % UC_LBFGS_PAIRS
                var s = ps.unsafe_offset(at * k)
                var u = py.unsafe_offset(at * k)
                var c = ssub(al[unsafe_offset=at], sdiv(_kdot(u, d, k), _kdot(s, u, k)))
                for j in range(k):
                    d[unsafe_offset=j] = sadd(d[unsafe_offset=j], smul(c, s[unsafe_offset=j]))
            for j in range(k):
                d[unsafe_offset=j] = -d[unsafe_offset=j]
        else:
            for i in range(k):
                d[unsafe_offset=i] = -_kdot(h.unsafe_offset(i * k), g, k)
        var slope = _kdot(g, d, k)
        if not (slope < Float32(0.0)):
            fresh = True
            for j in range(k):
                d[unsafe_offset=j] = -g[unsafe_offset=j]
            slope = _kdot(g, d, k)
        var widest = Float32(0.0)
        for j in range(k):
            if abs(d[unsafe_offset=j]) > widest:
                widest = abs(d[unsafe_offset=j])
        if not (widest > Float32(0.0)):
            return (it, True)  # a zero gradient
        # the step along d: one evaluation a trial
        var grow = fresh or method == SS_UCM_CG
        var a = Float32(1.0)
        if grow or widest > Float32(4.0):
            a = sdiv(Float32(1.0) if grow else Float32(4.0), widest)
        var taken = Float32(0.0)
        var ft = f
        var refine = grow  # one trial more at the least point of the parabola through f, its slope and the step taken
        for _ in range(24):
            for j in range(k):
                tr[unsafe_offset=j] = _clamp(sadd(th[unsafe_offset=j], smul(a, d[unsafe_offset=j])))
            var fa = _objective[W](flags, period, nt, n, nb, y, lt, ws, tr, scale, var_out, res)
            if fa < ft and fa <= sadd(f, smul(Float32(1.0e-4), smul(a, slope))):
                taken = a
                ft = fa
                if grow:
                    a = smul(Float32(2.0), a)
                    continue
            elif taken == Float32(0.0):
                grow = False
                a = smul(Float32(0.5), a)
                continue
            if not refine:
                break
            refine = False
            grow = False
            var bend = ssub(ssub(ft, f), smul(taken, slope))
            if not (bend > Float32(0.0)):
                break
            a = sdiv(smul(Float32(-0.5), smul(slope, smul(taken, taken))), bend)
        it += 1
        if taken == Float32(0.0):
            if fresh or method == SS_UCM_NEWTON or method == SS_UCM_NCG:
                return (it, True)  # no lower point along the direction: the objective's own precision
            fresh = True
            pairs = 0
            head = 0
            _row_set(to, th, k)
            _row_set(go, g, k)
            continue
        _row_set(to, th, k)
        _row_set(go, g, k)
        for j in range(k):
            th[unsafe_offset=j] = _clamp(sadd(th[unsafe_offset=j], smul(taken, d[unsafe_offset=j])))
        if method == SS_UCM_CG:
            fresh = False
        if ssub(f, ft) <= smul(UC_FLAT, sadd(abs(ft), Float32(1.0))):
            return (it, True)


@always_inline
def _uc_powell[W: Int](
    flags: Int, period: Int, nt: Int, n: Int, nb: Int, y: SP, lt: SP, ws: SP, scale: Float32, maxiter: Int, k: Int,
    th: SP, w: SP, var_out: SP, res: SP,
) -> Tuple[Int, Bool]:
    """Minimise the objective from th, in place, by Powell's method: each iteration minimises along the k directions of
    its set in turn, then, when the point as far again beyond the iteration's whole move is lower and the move is not
    most of one direction's, along the move, which takes the place of the direction that gained most. A line's minimum is
    bracketed by doubling from a step of 1, then closed by golden sections to 1e-3. Stops when an iteration lowers the
    objective by at most 1e-6 (|f| + 1). Returns (iterations, stopped before maxiter)."""
    var to = w
    var tr = to.unsafe_offset(k)
    var mv = tr.unsafe_offset(k)
    var u = mv.unsafe_offset(k)
    for i in range(k):
        for j in range(k):
            u[unsafe_offset=i * k + j] = Float32(1.0) if i == j else Float32(0.0)
    var f = UC_FAIL
    var it = 0
    while it < maxiter:  # the optimizer's iterations (serial by nature)
        _row_set(to, th, k)
        var f0 = f
        var drop = Float32(0.0)
        var gained = 0
        for i in range(k + 1):  # the set's directions, then the iteration's whole move
            var dirs = u.unsafe_offset(i * k)
            if i == k:
                for j in range(k):
                    mv[unsafe_offset=j] = ssub(th[unsafe_offset=j], to[unsafe_offset=j])
                dirs = mv
            # one line: phase 0 the value at 0 (the first line of all) or, of the move, at twice it; 1 and 2 the first
            # steps each way, 3 the doubling, 4 the golden sections of (e0, mid, e1)
            var phase = 0 if (i == k or f == UC_FAIL) else 1
            var probe = Float32(0.0) if i < k else Float32(1.0)
            if phase == 1:
                probe = Float32(1.0)
            var before = f
            var mid = Float32(0.0)
            var e0 = Float32(0.0)
            var e1 = Float32(0.0)
            var toward1 = True
            for _ in range(64):
                for j in range(k):
                    tr[unsafe_offset=j] = _clamp(sadd(th[unsafe_offset=j], smul(probe, dirs[unsafe_offset=j])))
                var fp = _objective[W](flags, period, nt, n, nb, y, lt, ws, tr, scale, var_out, res)
                if phase == 0:
                    if i < k:
                        f = fp
                        f0 = fp
                        before = fp
                        if f == UC_FAIL:
                            return (it, False)
                    else:
                        if not (fp < f0):
                            break
                        var a = ssub(ssub(f0, f), drop)
                        var c = ssub(f0, fp)
                        var bend = sadd(ssub(f0, smul(Float32(2.0), f)), fp)
                        if not (smul(Float32(2.0), smul(bend, smul(a, a))) < smul(drop, smul(c, c))):
                            break
                    phase = 1
                    probe = Float32(1.0)
                    continue
                if phase == 1:
                    if fp < f:
                        mid = probe
                        f = fp
                        phase = 3
                        probe = Float32(2.0)
                    else:
                        e1 = probe
                        phase = 2
                        probe = Float32(-1.0)
                    continue
                if phase == 2:
                    if fp < f:
                        mid = probe
                        f = fp
                        phase = 3
                        probe = Float32(-2.0)
                        continue
                    e0 = probe
                    phase = 4
                elif phase == 3:
                    if fp < f and abs(probe) < Float32(64.0):
                        e0 = mid
                        mid = probe
                        f = fp
                        probe = smul(Float32(2.0), probe)
                        continue
                    e1 = probe
                    phase = 4
                else:
                    if fp < f:
                        if toward1:
                            e0 = mid
                        else:
                            e1 = mid
                        mid = probe
                        f = fp
                    elif toward1:
                        e1 = probe
                    else:
                        e0 = probe
                if abs(ssub(e1, e0)) <= Float32(1.0e-3):
                    break
                toward1 = abs(ssub(e1, mid)) > abs(ssub(e0, mid))
                probe = sadd(mid, smul(Float32(0.381966), ssub(e1 if toward1 else e0, mid)))
            for j in range(k):
                th[unsafe_offset=j] = _clamp(sadd(th[unsafe_offset=j], smul(mid, dirs[unsafe_offset=j])))
            if i < k:
                if ssub(before, f) > drop:
                    drop = ssub(before, f)
                    gained = i
            elif mid != Float32(0.0):
                _row_set(u.unsafe_offset(gained * k), u.unsafe_offset((k - 1) * k), k)
                for j in range(k):
                    u[unsafe_offset=(k - 1) * k + j] = smul(mid, mv[unsafe_offset=j])
        it += 1
        if ssub(f0, f) <= smul(UC_FLAT, sadd(abs(f), Float32(1.0))):
            return (it, True)
    return (it, False)


@always_inline
def _uc_nelder_mead[W: Int](
    flags: Int, period: Int, nt: Int, n: Int, nb: Int, y: SP, lt: SP, ws: SP, scale: Float32, maxiter: Int, k: Int,
    nm: SP, var_out: SP, res: SP,
) -> Tuple[Int, Bool]:
    """Nelder-Mead (module docstring) from the point in nm's first k words, which hold the best vertex at the end.
    Returns (iterations, converged)."""
    # the simplex: rows of k words, then the k + 1 objective words, then the centroid and three trial points
    var fv = nm.unsafe_offset((k + 1) * k)
    var cen = fv.unsafe_offset(k + 1)
    var xr = cen.unsafe_offset(k)
    var xe = xr.unsafe_offset(k)
    var xc = xe.unsafe_offset(k)
    var tmpv = xc.unsafe_offset(k)
    var wk = tmpv.unsafe_offset(k)  # k words of 1 / k (the centroid's weights)
    var inv_k = sdiv(Float32(1.0), Float32(k))
    for j in range(k):
        wk[unsafe_offset=j] = inv_k
    for i in range(1, k + 1):
        for j in range(k):
            nm[unsafe_offset=i * k + j] = _clamp(sadd(nm[unsafe_offset=j], Float32(0.5) if j == i - 1 else Float32(0.0)))
    for i in range(k + 1):
        fv[unsafe_offset=i] = _objective[W](flags, period, nt, n, nb, y, lt, ws, nm.unsafe_offset(i * k), scale, var_out, res)
    var it = 0
    var converged = False
    while it < maxiter:  # the optimizer's iterations (serial by nature)
        # stable insertion sort of the vertices by their objective words (ties keep index order: PINNED)
        for i in range(1, k + 1):
            var j = i
            while j > 0 and fv[unsafe_offset=j] < fv[unsafe_offset=j - 1]:
                var tf = fv[unsafe_offset=j]
                fv[unsafe_offset=j] = fv[unsafe_offset=j - 1]
                fv[unsafe_offset=j - 1] = tf
                _row_set(tmpv, nm.unsafe_offset(j * k), k)
                _row_set(nm.unsafe_offset(j * k), nm.unsafe_offset((j - 1) * k), k)
                _row_set(nm.unsafe_offset((j - 1) * k), tmpv, k)
                j -= 1
        var spread_ok = True
        for i in range(1, k + 1):
            for j in range(k):
                if abs(ssub(nm[unsafe_offset=i * k + j], nm[unsafe_offset=j])) > Float32(1.0e-5):
                    spread_ok = False
        var fbest = fv[unsafe_offset=0]
        var fworst = fv[unsafe_offset=k]
        if spread_ok and ssub(fworst, fbest) <= smul(Float32(1.0e-6), sadd(abs(fbest), Float32(1.0))):
            converged = True
            break
        it += 1
        for j in range(k):
            cen[unsafe_offset=j] = tdot[8](wk, 1, nm.unsafe_offset(j), k, k)
        for j in range(k):
            xr[unsafe_offset=j] = _clamp(sadd(cen[unsafe_offset=j], ssub(cen[unsafe_offset=j], nm[unsafe_offset=k * k + j])))
        var fr = _objective[W](flags, period, nt, n, nb, y, lt, ws, xr, scale, var_out, res)
        if fr < fv[unsafe_offset=0]:
            for j in range(k):
                xe[unsafe_offset=j] = _clamp(sadd(cen[unsafe_offset=j], smul(Float32(2.0), ssub(xr[unsafe_offset=j], cen[unsafe_offset=j]))))
            var fe = _objective[W](flags, period, nt, n, nb, y, lt, ws, xe, scale, var_out, res)
            if fe < fr:
                _row_set(nm.unsafe_offset(k * k), xe, k)
                fv[unsafe_offset=k] = fe
            else:
                _row_set(nm.unsafe_offset(k * k), xr, k)
                fv[unsafe_offset=k] = fr
            continue
        if fr < fv[unsafe_offset=k - 1]:
            _row_set(nm.unsafe_offset(k * k), xr, k)
            fv[unsafe_offset=k] = fr
            continue
        var shrink = False
        if fr < fv[unsafe_offset=k]:
            for j in range(k):
                xc[unsafe_offset=j] = _clamp(sadd(cen[unsafe_offset=j], smul(Float32(0.5), ssub(xr[unsafe_offset=j], cen[unsafe_offset=j]))))
            var fc = _objective[W](flags, period, nt, n, nb, y, lt, ws, xc, scale, var_out, res)
            if fc <= fr:
                _row_set(nm.unsafe_offset(k * k), xc, k)
                fv[unsafe_offset=k] = fc
            else:
                shrink = True
        else:
            for j in range(k):
                xc[unsafe_offset=j] = _clamp(sadd(cen[unsafe_offset=j], smul(Float32(0.5), ssub(nm[unsafe_offset=k * k + j], cen[unsafe_offset=j]))))
            var fc = _objective[W](flags, period, nt, n, nb, y, lt, ws, xc, scale, var_out, res)
            if fc < fv[unsafe_offset=k]:
                _row_set(nm.unsafe_offset(k * k), xc, k)
                fv[unsafe_offset=k] = fc
            else:
                shrink = True
        if shrink:
            for i in range(1, k + 1):
                for j in range(k):
                    nm[unsafe_offset=i * k + j] = sadd(nm[unsafe_offset=j], smul(Float32(0.5), ssub(nm[unsafe_offset=i * k + j], nm[unsafe_offset=j])))
                fv[unsafe_offset=i] = _objective[W](flags, period, nt, n, nb, y, lt, ws, nm.unsafe_offset(i * k), scale, var_out, res)
    # the best vertex (the simplex is unsorted after the last move: take the least word, ties to the lower index)
    var best = 0
    for i in range(1, k + 1):
        if fv[unsafe_offset=i] < fv[unsafe_offset=best]:
            best = i
    if best > 0:
        _row_set(nm, nm.unsafe_offset(best * k), k)
    return (it, converged)


@always_inline
def uc_fit_one[W: Int, SEARCH: Bool = False](
    b: Int, nt: Int, n: Int, nb: Int, flags: Int, period: Int, maxiter: Int, x: SP, start: SP, has_start: Int,
    smean: SP, scov: SP, pm: SP, pc: SP, llt: SP, out_mean: SP, out_cov: SP, extra: SP, out_pred: SP, keep_pred: Int,
    ws: SP, xmask: Int, x_innov: SP, x_scov: SP, x_gain: SP, x_pmean: SP, x_pcov: SP, x_llt: SP, keep_llt: Int,
    x_sdist: SP, keep_sdist: Int, method: Int = 0,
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
    (`_uc_disturbance_put`). SEARCH False: Nelder-Mead; True: the optimizer `method` names (SS_UCM_*), an instance of
    its own, so that the default's kernel holds none of them. Returns 0, or the status word (SS_ST_UC_FAILED when no
    variances give a likelihood; the smoother's refusal)."""
    if (flags & SS_UC_LEVEL) == 0:
        # (2026-12-15) statsmodels' default model, the irregular component alone: one flag test per series fit
        return _uc_irregular_one[W](b, nt, n, nb, x, smean, scov, pm, pc, llt, out_mean, out_cov, extra, out_pred,
                                    keep_pred, ws, xmask, x_innov, x_scov, x_gain, x_pmean, x_pcov, x_llt, keep_llt)
    var k = uc_params(flags, period)
    var y = x.unsafe_offset(b * nt)
    var lt = llt.unsafe_offset(b * nt)
    var f = wmat(ws, nb, W_UF)
    var v = wmat(ws, nb, W_UV)
    _uc_static(flags, period, n, f, v)
    if gj_inverse[W](f, n, wmat(ws, nb, W_AUG), wmat(ws, nb, W_LP)) != 0:
        return ss_status(SS_ST_UC_FAILED, 0)
    var scale = _uc_scale(y, nt, lt)
    # the optimizer's words: the likelihood's two results, the k variances, then theta and the method's own
    var res = wsig(ws, nb, 0)
    var var_out = res.unsafe_offset(2)
    var nm = var_out.unsafe_offset(k)
    var even = slog(sdiv(Float32(1.0), Float32(k)))
    for j in range(k):
        nm[unsafe_offset=j] = _clamp(slog(sdiv(sload(start, j), scale)) if has_start != 0 else even)
    var it = 0
    var converged = False
    comptime if SEARCH:
        var own = nm.unsafe_offset(k)
        var done: Tuple[Int, Bool]
        if method == SS_UCM_POWELL:
            done = _uc_powell[W](flags, period, nt, n, nb, y, lt, ws, scale, maxiter, k, nm, own, var_out, res)
        else:
            done = _uc_descend[W](method, flags, period, nt, n, nb, y, lt, ws, scale, maxiter, k, nm, own, var_out, res)
        it = done[0]
        converged = done[1]
    else:
        var done = _uc_nelder_mead[W](flags, period, nt, n, nb, y, lt, ws, scale, maxiter, k, nm, var_out, res)
        it = done[0]
        converged = done[1]
    var fbest: Float32
    if keep_llt != 0:
        # statsmodels' llf_obs asked: the best point's evaluation (the one llf comes from) keeps its terms
        fbest = _objective_body[W, True](flags, period, nt, n, nb, y, lt, ws, nm, scale, var_out, res,
                                         x_llt.unsafe_offset(b * nt))
    else:
        fbest = _objective[W](flags, period, nt, n, nb, y, lt, ws, nm, scale, var_out, res)
    if fbest == UC_FAIL:
        return ss_status(SS_ST_UC_FAILED, 0)
    var ex = extra.unsafe_offset(b * (k + UC_EXTRA))
    for j in range(k):
        ex[unsafe_offset=j] = var_out[unsafe_offset=j]
    var llf = res[unsafe_offset=0]
    var used = res[unsafe_offset=1]
    ex[unsafe_offset=k] = llf
    ex[unsafe_offset=k + 1] = sadd(smul(Float32(-2.0), llf), smul(Float32(2.0), Float32(k)))
    ex[unsafe_offset=k + 2] = sadd(smul(Float32(-2.0), llf), smul(Float32(k), slog(used)))
    ex[unsafe_offset=k + 3] = used
    ex[unsafe_offset=k + 4] = Float32(it)
    ex[unsafe_offset=k + 5] = Float32(1.0) if converged else Float32(0.0)
    # the smoother at the fitted variances, from the approximate diffuse prior
    var p0 = wmat(ws, nb, W_UP0)
    _uc_prior(n, scale, p0)
    var q = wmat(ws, nb, W_UQ)
    # (the asked intermediate results come from this filter, statsmodels' approximate diffuse one, in its layout)
    var st = kf_filter_one[W](
        b, nt, n, 1, nb, x, f, 0, v, 0, q, 0, v.unsafe_offset(n), 0, v.unsafe_offset(n).unsafe_offset(1), 0, v.unsafe_offset(2 * n).unsafe_offset(1), 0, v.unsafe_offset(2 * n).unsafe_offset(2), 0, p0, 0,
        smean, 1, scov, 1, pm, pc, 1, llt, ws, xmask, x_innov, x_scov, x_gain, x_pmean, x_pcov, 0,
    )
    if st != Int32(0):
        return st
    if keep_pred != 0:
        # the one-step-ahead predictions: the filter's predicted means (pm, B x T x n; the smoother below reads them
        # and writes none) through the observation. One dot per step
        var pmb = pm.unsafe_offset(b * nt * n)
        var pr = out_pred.unsafe_offset(b * nt)
        for t in range(nt):  # the steps' predicted observations (independent: one dot each)
            pr[unsafe_offset=t] = _uc_observe[W](v, n, pmb.unsafe_offset(t * n))
    st = kf_smooth_one[W](b, nt, n, nb, f, 0, q, 0, smean, scov, pm, pc, ws)
    if st != Int32(0):
        return st
    var sm = smean.unsafe_offset(b * nt * n)
    var sc = scov.unsafe_offset(b * nt * n * n)
    if keep_sdist != 0:
        # statsmodels' smoothed_state_disturbance from the smoothed means (F at f, the zero offsets at v + n + 1)
        _uc_disturbance_put[W](b, nt, n, flags, period, f, v.unsafe_offset(n).unsafe_offset(1), sm, x_sdist)
    var om = out_mean.unsafe_offset(b * n * nt)
    var oc = out_cov.unsafe_offset(b * n * n * nt)
    for t in range(nt):
        for i in range(n):
            om[unsafe_offset=i * nt + t] = sm[unsafe_offset=t * n + i]
            for j in range(n):
                oc[unsafe_offset=(i * n + j) * nt + t] = sc[unsafe_offset=(t * n + i) * n + j]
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
    var y = x.unsafe_offset(b * nt)
    var lt = llt.unsafe_offset(b * nt)
    var m = 0
    for t in range(nt):  # the observed steps' squares, then one tree sum (serial by nature: a compaction)
        if not is_missing(y[unsafe_offset=t]):
            var z = sload(y, t)
            lt[unsafe_offset=m] = smul(z, z)
            m += 1
    if m == 0:
        return ss_status(SS_ST_UC_FAILED, 0)
    var s2 = sdiv(tree_sum(lt, m), Float32(m))
    if not (s2 > Float32(0.0)):
        return ss_status(SS_ST_UC_FAILED, 0)
    var log2pis2 = slog(smul(Float32(6.283185307179586), s2))
    for t in range(nt):  # each step's Gaussian term (0 for a missing one)
        lt[unsafe_offset=t] = Float32(0.0)
        if not is_missing(y[unsafe_offset=t]):
            var z = sload(y, t)
            lt[unsafe_offset=t] = smul(Float32(-0.5), sadd(log2pis2, sdiv(smul(z, z), s2)))
    if keep_llt != 0:
        copy_words(x_llt.unsafe_offset(b * nt), lt, nt)  # statsmodels' llf_obs (task T10), before the in-place tree sum
    var llf = tree_sum(lt, nt)
    var used = Float32(nt)  # statsmodels' nobs_effective: every step, for this model has no burn
    var ex = extra.unsafe_offset(b * (1 + UC_EXTRA))
    ex[unsafe_offset=0] = s2
    ex[unsafe_offset=1] = llf
    ex[unsafe_offset=2] = sadd(smul(Float32(-2.0), llf), Float32(2.0))
    ex[unsafe_offset=3] = sadd(smul(Float32(-2.0), llf), slog(used))
    ex[unsafe_offset=4] = used
    ex[unsafe_offset=5] = Float32(0.0)
    ex[unsafe_offset=6] = Float32(1.0)
    # the smoothed state that does nothing (n = 1): statsmodels' `_unused_state` is initialized KNOWN, mean 0 and
    # covariance 0 (structural.py `initialize_default`: "The state is then irrelevant and we can't put it as diffuse,
    # since then the filter will never leave the diffuse state": init.set(0, 'known', constant=[0])), and is never
    # observed (design 0) nor moved (transition 0, no noise), so its smoothed mean and covariance are 0 at every step.
    # (2026-12-15 audit: the first step's covariance was written as the approximate diffuse 1e6; statsmodels answers 0.)
    # Written as such: the RTS smoother would divide by the zero predicted covariance
    var om = out_mean.unsafe_offset(b * n * nt)
    var oc = out_cov.unsafe_offset(b * n * n * nt)
    for t in range(nt):  # the smoothed state's steps (one state)
        om[unsafe_offset=t] = Float32(0.0)
        oc[unsafe_offset=t] = Float32(0.0)
    if keep_pred != 0:
        # the one-step-ahead predictions: the state is never observed (design 0), so every prediction is 0, as
        # statsmodels' predict of this model
        var pr = out_pred.unsafe_offset(b * nt)
        for t in range(nt):  # the steps' predictions
            pr[unsafe_offset=t] = Float32(0.0)
    if xmask != 0:
        # the intermediate results (task T10), statsmodels' filter of this model in its layout (n = m = 1, time last):
        # the known zero state predicts 0 at every step (design 0), so the innovation is the observation (NaN when
        # missing), its covariance s2_irregular (Z P Z' + H with Z = 0), the gain 0, the predicted state and its
        # covariance 0 (steps 0 .. nt). No smoothed disturbance: the model has no stochastic state (k_posdef 0)
        for t in range(nt):  # the steps (independent)
            if (xmask & SS_X_INNOV) != 0:
                x_innov[unsafe_offset=b * nt + t] = sload(y, t)
            if (xmask & SS_X_SCOV) != 0:
                x_scov[unsafe_offset=b * nt + t] = s2
            if (xmask & SS_X_GAIN) != 0:
                x_gain[unsafe_offset=b * nt + t] = Float32(0.0)
        if (xmask & SS_X_PRED) != 0:
            for t in range(nt + 1):  # the predicted steps 0 .. nt
                x_pmean[unsafe_offset=b * (nt + 1) + t] = Float32(0.0)
                x_pcov[unsafe_offset=b * (nt + 1) + t] = Float32(0.0)
    return Int32(0)
