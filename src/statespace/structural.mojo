# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Structural time-series models (statsmodels' UnobservedComponents) fitted by maximum likelihood (lane nf-kalman,
2026-12-01): ONE body fits one series whole (the likelihood, the optimizer, the smoother), called by the device
kernel (one thread per series) and the host column (one task per block of series). No launch, no allocation.

THE MODEL. y_t = level_t + seasonal_t + frequency seasonals_t + cycle_t + autoregression_t + x_t' beta + e_t, any of them
left out; e ~ N(0, s2_irregular). The host writes a model's states, matrices and parameters as words once a fit
(statespace/uc_spec.mojo); statespace/components.mojo filters and smooths whatever they hold, at most 16 states. The
components start diffuse, the autoregression from its stationary distribution.

THE OPTIMIZER. Nelder-Mead over theta: log(variance_i / scale), scale the variance of the series' first differences (1 for
a constant series; PINNED), then the cycle's frequency and damping and the partial autocorrelations through their own maps
(components.mojo `uc_constrain`); the regressors' coefficients are solved at each point, not searched. Coefficients 1, 2,
1/2, 1/2; the start is every variance = scale / their count (or the caller's start; `uc_start`), the simplex steps 0.5 in
theta; theta is clamped to [-30, 30]. PINNED DECISIONS: the vertices
are ordered by their objective words with ties kept in index order (a stable insertion sort); a failed likelihood
(a refusal inside the filter) is +inf; the stopping test is f_worst - f_best <= 1e-6 (|f_best| + 1) and every
|theta_i - theta_best| <= 1e-5, on the words; at most `maxiter` iterations. The other methods of statsmodels' fit
(`_uc_descend`: BFGS, L-BFGS, CG, Newton, Newton-CG; `_uc_powell`) minimise the same objective over the same theta from
the same start, in an instance of their own.

THE SMOOTHER runs at the fitted parameters over the steps the last pass of the filter kept; the smoothed states and
covariances are returned transposed to statsmodels' (k_states, nobs) layout, in the caller's units. statsmodels' default
smooths from an approximate diffuse prior (variance 1e6); this is that prior's limit, which its results approach to about
one part in a million.
"""
from statespace.arith import SP, sadd, ssub, smul, sdiv, slog, sload, is_missing, tdot, tree_sum
from statespace.mat import copy_words
from statespace.request import (
    ss_status, SS_ST_UC_FAILED, SS_X_INNOV, SS_X_SCOV, SS_X_GAIN, SS_X_PRED,
    SS_UCM_BFGS, SS_UCM_LBFGS, SS_UCM_CG, SS_UCM_NEWTON, SS_UCM_NCG, SS_UCM_POWELL, SS_UCP_SMOOTHED, SS_UCP_DYNAMIC,
    SS_UCP_DYNAMIC_FILTERED, SS_UCP_PREDICTED, SS_UCP_SIGNAL, UCS_N, UCS_K, UCS_KX, UCS_IRR, UCS_XS, UCS_EXACT, UCS_ND, UCS_IDLE, UCS_NQ, UCS_HEAD,
)
from statespace.kalman import wmat
from statespace.components import (
    U_T, U_F1, U_OPT, UV_H, UV_T1, UV_T2, UV_T3, UV_B, uw, uvec, uc_clamp as _clamp, uc_constrain, uc_unconstrain, uc_start,
    uc_model, uc_row, uc_explained, uc_shift, uc_units, uc_units_cov, uc_run, uc_extras, uc_smooth,
)

comptime UC_DIFFUSE = Float32(1.0e6)
#: the objective of a failed likelihood (PINNED: a finite word above every likelihood the filter returns)
comptime UC_FAIL = Float32(3.0e38)

#: the extra outputs per series after the parameters: llf, aic, bic, nobs used, iterations, converged
comptime UC_EXTRA = 6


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
def _objective[W: Int](
    spec: SP, nt: Int, y: SP, xr: SP, lt: SP, ws: SP, theta: SP, scale: Float32, var_out: SP,
) -> Float32:
    """-llf at theta, its parameters left in var_out (UC_FAIL when the likelihood fails: PINNED)."""
    uc_constrain(spec, theta, scale, var_out, uvec(ws, W, UV_T1))
    if uc_run[W, False](spec, nt, y, xr, var_out, False, lt, ws, lt, lt, lt, lt) != 0:
        return UC_FAIL
    var f = -tree_sum(lt, nt)
    return f if f < UC_FAIL else UC_FAIL  # (a NaN too)


@always_inline
def _row_set(dst: SP, src: SP, k: Int):
    for j in range(k):
        dst[unsafe_offset=j] = src[unsafe_offset=j]


@always_inline
def _uc_observe[W: Int](xs: Int, kx: Int, n: Int, xr: SP, t: Int, state: SP, ws: SP) -> Float32:
    """The predicted observation of step t at the state `state`: h' state and the regressors' part, the filter's own form of
    it (components.mojo `uc_filter`'s innovation), so a prediction is the word the filter took off the observation. xs, kx:
    the model's UCS_XS and UCS_KX, read once by the caller."""
    var h = uvec(ws, W, UV_H)
    uc_row(xs, kx, xr, t, h)
    return sadd(tdot[W](h, 1, state, 1, n), uc_explained(kx if xs < 0 else 0, xr, t, uvec(ws, W, UV_B)))


@always_inline
def _uc_ahead[W: Int](xs: Int, kx: Int, n: Int, xr: SP, first: Int, last: Int, ws: SP, o: SP):
    """The observations of steps first .. last - 1 by the transition alone, from the state in UV_T3 (step first - 1's)."""
    var f = wmat(ws, W, U_T)
    var state = uvec(ws, W, UV_T3)
    var moved = uvec(ws, W, UV_T2)
    for t in range(first, last):  # the steps ahead (serial by nature: each reads the previous state)
        for i in range(n):
            moved[unsafe_offset=i] = tdot[W](f.unsafe_offset(i * n), 1, state, 1, n)
        o[unsafe_offset=t] = _uc_observe[W](xs, kx, n, xr, t, moved, ws)
        copy_words(state, moved, n)


@always_inline
def uc_forecast_one[W: Int](b: Int, steps: Int, spec: SP, xs: SP, params: SP, xreg: SP, dst: SP, ws: SP) -> Int32:
    """THE OUT-OF-SAMPLE FORECASTS of series b (statsmodels' UnobservedComponentsResults.forecast and the part of
    predict past the sample): from its last filtered state (xs + b n: the smoothed state at the last step, which is the
    filtered one) and its fitted parameters (b's row of `params`), `steps` predictions of the state by the transition and of
    the observation, to dst + b steps. The regressors `xreg` (steps rows a series), the state and the coefficients are all
    in the caller's units. The irregular-only model's state does nothing (design 0): every forecast is 0, as statsmodels'.
    Returns 0."""
    var n = uw(spec, UCS_N)
    var k = uw(spec, UCS_K)
    var kx = uw(spec, UCS_KX)
    var beta_state = uw(spec, UCS_XS)  # the regressors' first state, -1 when their coefficients are parameters
    var kb = kx if beta_state < 0 else 0
    var par = params.unsafe_offset(b * (k + kb))
    _ = uc_model(spec, par, ws, W)
    copy_words(uvec(ws, W, UV_H), spec.unsafe_offset(UCS_HEAD), n)
    copy_words(uvec(ws, W, UV_B), par.unsafe_offset(k), kb)
    copy_words(uvec(ws, W, UV_T3), xs.unsafe_offset(b * n), n)
    _uc_ahead[W](beta_state, kx, n, xreg.unsafe_offset(b * steps * kx), 0, steps, ws, dst.unsafe_offset(b * steps))
    return Int32(0)


@always_inline
def uc_predict_one[W: Int](
    b: Int, nt: Int, spec: SP, x: SP, xreg: SP, xrows: Int, params: SP, info: Int, d: Int, span: Int,
    smean: SP, scov: SP, pm: SP, pc: SP, llt: SP, dst: SP, ws: SP,
) -> Int32:
    """THE PREDICTIONS of series b at the fitted parameters (b's row of `params`) of the steps 0 .. span - 1, to
    dst + b span: the fit's own filter again over the series, then by `info`
    (statespace/request.mojo SS_UCP_*): the observation of the FILTERED state, of the SMOOTHED state, or, DYNAMIC from
    step d < min(nt, span), the one-step-ahead predictions of the steps before d (DYNAMIC_FILTERED: their filtered
    states' observations), then the predictions of the predicted state of d by the transition alone (statsmodels'
    `dynamic`: the observations from d on are not used). The steps from nt on
    continue by the transition from the last state each form holds. SS_UCP_PREDICTED is every step's one-step-ahead
    prediction, and SS_UCP_SIGNAL added to `info` leaves the regressors' part out (statsmodels' signal_only). `xreg` holds
    xrows >= max(nt, span) rows a series, in the
    columns' units. Returns 0, or SS_ST_UC_FAILED when the parameters give no likelihood."""
    var n = uw(spec, UCS_N)
    var kx = uw(spec, UCS_KX)
    var xs = uw(spec, UCS_XS)
    var o = dst.unsafe_offset(b * span)
    var y = x.unsafe_offset(b * nt)
    var xr = xreg.unsafe_offset(b * xrows * kx)
    var par = params.unsafe_offset(b * (uw(spec, UCS_K) + (kx if xs < 0 else 0)))
    var pmb = pm.unsafe_offset(b * nt * n)
    var pcb = pc.unsafe_offset(b * nt * n * n)
    var smb = smean.unsafe_offset(b * nt * n)
    var scb = scov.unsafe_offset(b * nt * n * n)
    if uc_run[W, True](spec, nt, y, xr, par, True, llt.unsafe_offset(b * nt), ws, pmb, pcb, scb, smb) != 0:
        return ss_status(SS_ST_UC_FAILED, 0)
    var form = info % SS_UCP_SIGNAL
    if form == SS_UCP_SMOOTHED:
        var r = sload(par, 0) if uw(spec, UCS_IRR) != 0 else Float32(0.0)
        uc_smooth[W](spec, nt, y, xr, r, ws, pmb, pcb, smb, scb, dst, 0)
    var beta = uvec(ws, W, UV_B)
    var shift = uc_shift(spec, beta)
    if info >= SS_UCP_SIGNAL and xs < 0:
        for j in range(kx):
            beta[unsafe_offset=j] = Float32(0.0)
    var inside = min(nt, span)
    var at = nt
    var last = smb.unsafe_offset((nt - 1) * n)
    var held = pmb if form == SS_UCP_PREDICTED else smb
    if form == SS_UCP_DYNAMIC or form == SS_UCP_DYNAMIC_FILTERED:
        inside = d
        at = d + 1
        last = pmb.unsafe_offset(d * n)
        o[unsafe_offset=d] = _uc_observe[W](xs, kx, n, xr, d, last, ws)
        if form == SS_UCP_DYNAMIC:
            held = pmb
    for t in range(inside):  # the steps' observations of the states held (independent: one dot each)
        o[unsafe_offset=t] = _uc_observe[W](xs, kx, n, xr, t, held.unsafe_offset(t * n), ws)
    copy_words(uvec(ws, W, UV_T3), last, n)
    _uc_ahead[W](xs, kx, n, xr, at, span, ws, o)
    if info >= SS_UCP_SIGNAL and shift != Float32(0.0):
        for t in range(span):  # the columns' centres, which the level held
            o[unsafe_offset=t] = ssub(o[unsafe_offset=t], shift)
    return Int32(0)


# THE OTHER OPTIMIZERS (statsmodels' `method`), over the same theta and the same objective as Nelder-Mead. The gradient is
# the central difference of the objective at theta +- UC_GRAD_STEP and the Hessian its second difference at +- UC_HESS_STEP
# (both exact binary fractions, wide enough that the float32 likelihood's rounding does not lead the difference). Every
# evaluation of one kind is one place in a loop, so the kernel holds the likelihood's body a few times, not once a step.
comptime UC_GRAD_STEP = Float32(0.03125)
comptime UC_HESS_STEP = Float32(0.125)
#: the pairs L-BFGS keeps
comptime UC_LBFGS_PAIRS = 5
#: an iteration that lowers the objective by at most UC_FLAT (|f| + 1) is the last (Nelder-Mead's own objective test)
comptime UC_FLAT = Float32(1.0e-6)


@always_inline
def _kdot(a: SP, b: SP, k: Int) -> Float32:
    """The dot product of two parameter vectors (k words, in order)."""
    var s = Float32(0.0)
    for j in range(k):
        s = sadd(s, smul(a[unsafe_offset=j], b[unsafe_offset=j]))
    return s


@always_inline
def uc_pair(th: SP, to: SP, g: SP, go: SP, s: SP, u: SP, k: Int) -> Float32:
    """s'u of the last step's pair, the step th - to and the gradient's change g - go; the pair is written to s and u
    only where s'u > 0. L-BFGS's full memory keeps its oldest pair in that very slot: a pair that is not taken must not
    be written over it."""
    var sy = Float32(0.0)
    for j in range(k):
        sy = sadd(sy, smul(ssub(th[unsafe_offset=j], to[unsafe_offset=j]), ssub(g[unsafe_offset=j], go[unsafe_offset=j])))
    if sy > Float32(0.0):
        for j in range(k):
            s[unsafe_offset=j] = ssub(th[unsafe_offset=j], to[unsafe_offset=j])
            u[unsafe_offset=j] = ssub(g[unsafe_offset=j], go[unsafe_offset=j])
    return sy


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
    method: Int, spec: SP, nt: Int, y: SP, xr: SP, lt: SP, ws: SP, scale: Float32,
    maxiter: Int, k: Int, th: SP, w: SP, var_out: SP,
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
    while it < maxiter or it == 0:  # the optimizer's iterations (serial by nature)
        # the objective at the start, then its central differences at th (from the second iteration on the line search
        # has the objective at th: `ft`, the same words)
        for e in range(0 if it == 0 else 1, 2 * k + 1):
            _row_set(tr, th, k)
            var j = (e - 1) // 2 if e > 0 else 0
            var forward = e % 2 == 1
            if e > 0:
                tr[unsafe_offset=j] = sadd(th[unsafe_offset=j], UC_GRAD_STEP if forward else -UC_GRAD_STEP)
            var fe = _objective[W](spec, nt, y, xr, lt, ws, tr, scale, var_out)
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
            var sy = uc_pair(th, to, g, go, s, u, k)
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
                        var fc = _objective[W](spec, nt, y, xr, lt, ws, tr, scale, var_out)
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
            var fa = _objective[W](spec, nt, y, xr, lt, ws, tr, scale, var_out)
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
        f = ft
    return (it, False)


@always_inline
def _uc_powell[W: Int](
    spec: SP, nt: Int, y: SP, xr: SP, lt: SP, ws: SP, scale: Float32, maxiter: Int, k: Int,
    th: SP, w: SP, var_out: SP,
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
                var fp = _objective[W](spec, nt, y, xr, lt, ws, tr, scale, var_out)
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
    spec: SP, nt: Int, y: SP, xr: SP, lt: SP, ws: SP, scale: Float32, maxiter: Int, k: Int,
    nm: SP, var_out: SP,
) -> Tuple[Int, Bool]:
    """Nelder-Mead (module docstring) from the point in nm's first k words, which hold the best vertex at the end.
    Returns (iterations, converged)."""
    # the simplex: rows of k words, then the k + 1 objective words, then the centroid and three trial points
    var fv = nm.unsafe_offset((k + 1) * k)
    var cen = fv.unsafe_offset(k + 1)
    var xr_ = cen.unsafe_offset(k)
    var xe = xr_.unsafe_offset(k)
    var xc = xe.unsafe_offset(k)
    var tmpv = xc.unsafe_offset(k)
    var inv_k = sdiv(Float32(1.0), Float32(k))
    for i in range(1, k + 1):
        for j in range(k):
            nm[unsafe_offset=i * k + j] = _clamp(sadd(nm[unsafe_offset=j], Float32(0.5) if j == i - 1 else Float32(0.0)))
    for i in range(k + 1):
        fv[unsafe_offset=i] = _objective[W](spec, nt, y, xr, lt, ws, nm.unsafe_offset(i * k), scale, var_out)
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
        for j in range(k):  # the centroid of the k best vertices, in index order
            var c = Float32(0.0)
            for i in range(k):
                c = sadd(c, smul(inv_k, nm[unsafe_offset=i * k + j]))
            cen[unsafe_offset=j] = c
        for j in range(k):
            xr_[unsafe_offset=j] = _clamp(sadd(cen[unsafe_offset=j], ssub(cen[unsafe_offset=j], nm[unsafe_offset=k * k + j])))
        var fr = _objective[W](spec, nt, y, xr, lt, ws, xr_, scale, var_out)
        if fr < fv[unsafe_offset=0]:
            for j in range(k):
                xe[unsafe_offset=j] = _clamp(sadd(cen[unsafe_offset=j], smul(Float32(2.0), ssub(xr_[unsafe_offset=j], cen[unsafe_offset=j]))))
            var fe = _objective[W](spec, nt, y, xr, lt, ws, xe, scale, var_out)
            if fe < fr:
                _row_set(nm.unsafe_offset(k * k), xe, k)
                fv[unsafe_offset=k] = fe
            else:
                _row_set(nm.unsafe_offset(k * k), xr_, k)
                fv[unsafe_offset=k] = fr
            continue
        if fr < fv[unsafe_offset=k - 1]:
            _row_set(nm.unsafe_offset(k * k), xr_, k)
            fv[unsafe_offset=k] = fr
            continue
        # the contraction, toward the reflected point when it is the better of the two
        var outside = fr < fv[unsafe_offset=k]
        for j in range(k):
            var end = xr_[unsafe_offset=j] if outside else nm[unsafe_offset=k * k + j]
            xc[unsafe_offset=j] = _clamp(sadd(cen[unsafe_offset=j], smul(Float32(0.5), ssub(end, cen[unsafe_offset=j]))))
        var fc = _objective[W](spec, nt, y, xr, lt, ws, xc, scale, var_out)
        if (outside and fc <= fr) or (not outside and fc < fv[unsafe_offset=k]):
            _row_set(nm.unsafe_offset(k * k), xc, k)
            fv[unsafe_offset=k] = fc
            continue
        for i in range(1, k + 1):  # the shrink
            for j in range(k):
                nm[unsafe_offset=i * k + j] = sadd(nm[unsafe_offset=j], smul(Float32(0.5), ssub(nm[unsafe_offset=i * k + j], nm[unsafe_offset=j])))
            fv[unsafe_offset=i] = _objective[W](spec, nt, y, xr, lt, ws, nm.unsafe_offset(i * k), scale, var_out)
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
    b: Int, nt: Int, spec: SP, maxiter: Int, x: SP, xreg: SP, start: SP, has_start: Int,
    smean: SP, scov: SP, pm: SP, pc: SP, llt: SP, out_mean: SP, out_cov: SP, extra: SP, out_pred: SP, keep_pred: Int,
    ws: SP, xmask: Int, x_innov: SP, x_scov: SP, x_gain: SP, x_pmean: SP, x_pcov: SP, x_llt: SP, keep_llt: Int,
    x_sdist: SP, keep_sdist: Int, method: Int = 0,
) -> Int32:
    """Fit series b (module docstring) of the model `spec`, its regressors at xreg (nt rows a series). Writes extra (the
    parameters, then UC_EXTRA words: llf, aic, bic, nobs used,
    iterations, converged), the smoothed states (n, nt) to out_mean and covariances (n, n, nt) to out_cov, through
    the scratch smean (nt, n), scov (nt, n, n), pm, pc and the terms row llt; with keep_pred, the one-step-ahead
    predictions of the observations (nt) to out_pred + b nt (statsmodels' in-sample predict).
    THE INTERMEDIATE RESULTS (task T10), each only when asked: xmask (statespace/request.mojo SS_X_*) the filter's
    innovations, their covariances, statsmodels' gain and predicted states (components.mojo `uc_extras`); keep_llt the
    likelihood's terms at the fitted parameters (nt words to x_llt + b nt, their tree sum llf); keep_sdist the smoothed
    state disturbances. SEARCH False: Nelder-Mead; True: the optimizer `method` names (SS_UCM_*), an instance of
    its own, so that Nelder-Mead's kernel holds none of them. Returns 0, or SS_ST_UC_FAILED when no parameters give a
    likelihood."""
    var n = uw(spec, UCS_N)
    if uw(spec, UCS_IDLE) != 0:
        # (2026-12-15) statsmodels' default model, the irregular component alone: one flag test per series fit
        return _uc_irregular_one[W](b, nt, n, x, llt, out_mean, out_cov, extra, out_pred, keep_pred, xmask, x_innov, x_scov,
                                    x_gain, x_pmean, x_pcov, x_llt, keep_llt)
    var k = uw(spec, UCS_K)
    var kx = uw(spec, UCS_KX)
    var xs = uw(spec, UCS_XS)
    var kb = kx if xs < 0 else 0
    var y = x.unsafe_offset(b * nt)
    var xr = xreg.unsafe_offset(b * nt * kx)
    var lt = llt.unsafe_offset(b * nt)
    var scale = _uc_scale(y, nt, lt)
    # the optimizer's words: the parameters of the last point, then theta and the method's own
    var par = wmat(ws, W, U_OPT)
    var nm = par.unsafe_offset(k)
    if has_start != 0:
        uc_unconstrain(spec, start, scale, nm, wmat(ws, W, U_F1))
    else:
        uc_start(spec, nm)
    var it = 0
    var converged = False
    comptime if SEARCH:
        var own = nm.unsafe_offset(k)
        var done: Tuple[Int, Bool]
        if method == SS_UCM_POWELL:
            done = _uc_powell[W](spec, nt, y, xr, lt, ws, scale, maxiter, k, nm, own, par)
        else:
            done = _uc_descend[W](method, spec, nt, y, xr, lt, ws, scale, maxiter, k, nm, own, par)
        it = done[0]
        converged = done[1]
    else:
        var done = _uc_nelder_mead[W](spec, nt, y, xr, lt, ws, scale, maxiter, k, nm, par)
        it = done[0]
        converged = done[1]
    # the best point once more, its steps kept: the log-likelihood, the predictions and the smoother read them
    var pmb = pm.unsafe_offset(b * nt * n)
    var pcb = pc.unsafe_offset(b * nt * n * n)
    var sm = smean.unsafe_offset(b * nt * n)
    var sc = scov.unsafe_offset(b * nt * n * n)
    uc_constrain(spec, nm, scale, par, uvec(ws, W, UV_T1))
    if uc_run[W, True](spec, nt, y, xr, par, False, lt, ws, pmb, pcb, sc, sm) != 0:
        return ss_status(SS_ST_UC_FAILED, 0)
    if keep_llt != 0:
        copy_words(x_llt.unsafe_offset(b * nt), lt, nt)  # statsmodels' llf_obs, before the in-place tree sum
    var llf = tree_sum(lt, nt)
    if not (abs(llf) < UC_FAIL):
        return ss_status(SS_ST_UC_FAILED, 0)
    var beta = uvec(ws, W, UV_B)
    var shift = uc_shift(spec, beta)
    var ex = extra.unsafe_offset(b * (k + kb + UC_EXTRA))
    for j in range(k):
        ex[unsafe_offset=j] = par[unsafe_offset=j]
    var scales = spec.unsafe_offset(UCS_HEAD + 3 * n + n * n + kx)
    for j in range(kb):
        ex[unsafe_offset=k + j] = sdiv(beta[unsafe_offset=j], scales[unsafe_offset=j])
    # statsmodels' counts: the burn's steps are not in nobs_effective; with use_exact_diffuse every step is, and the
    # diffuse states are among the parameters of the criteria
    var exact = uw(spec, UCS_EXACT) != 0
    var nd = uw(spec, UCS_ND)
    var used = Float32(nt if exact else nt - nd)
    var free = Float32(k + kb + (nd if exact else 0))
    var tail = ex.unsafe_offset(k + kb)
    tail[unsafe_offset=0] = llf
    tail[unsafe_offset=1] = sadd(smul(Float32(-2.0), llf), smul(Float32(2.0), free))
    tail[unsafe_offset=2] = sadd(smul(Float32(-2.0), llf), smul(free, slog(used)))
    tail[unsafe_offset=3] = used
    tail[unsafe_offset=4] = Float32(it)
    tail[unsafe_offset=5] = Float32(1.0) if converged else Float32(0.0)
    var r = par[unsafe_offset=0] if uw(spec, UCS_IRR) != 0 else Float32(0.0)
    if xmask != 0:
        var prior = Float32(0.0) if exact else smul(UC_DIFFUSE, scale)
        uc_extras[W](spec, b, nt, y, xr, r, prior, ws, pmb, pcb, sc, xmask, x_innov, x_scov, x_gain, x_pmean, x_pcov)
    if keep_pred != 0:
        # the one-step-ahead predictions: the kept predicted means through the observation
        var pr = out_pred.unsafe_offset(b * nt)
        for t in range(nt):  # the steps' predicted observations (independent: one dot each)
            pr[unsafe_offset=t] = _uc_observe[W](xs, kx, n, xr, t, pmb.unsafe_offset(t * n), ws)
    var sd = x_sdist.unsafe_offset(b * uw(spec, UCS_NQ) * nt)
    uc_smooth[W](spec, nt, y, xr, r, ws, pmb, pcb, sm, sc, sd, keep_sdist)
    var om = out_mean.unsafe_offset(b * n * nt)
    var oc = out_cov.unsafe_offset(b * n * n * nt)
    for t in range(nt):
        uc_units(spec, shift, sm.unsafe_offset(t * n))
        uc_units_cov(spec, sc.unsafe_offset(t * n * n))
        for i in range(n):
            om[unsafe_offset=i * nt + t] = sm[unsafe_offset=t * n + i]
            for j in range(n):
                oc[unsafe_offset=(i * n + j) * nt + t] = sc[unsafe_offset=(t * n + i) * n + j]
    return Int32(0)


@always_inline
def _uc_irregular_one[W: Int](
    b: Int, nt: Int, n: Int, x: SP, llt: SP, out_mean: SP,
    out_cov: SP, extra: SP, out_pred: SP, keep_pred: Int, xmask: Int, x_innov: SP, x_scov: SP, x_gain: SP,
    x_pmean: SP, x_pcov: SP, x_llt: SP, keep_llt: Int,
) -> Int32:
    """THE IRREGULAR-ONLY MODEL, y_t = e_t, e ~ N(0, s2_irregular): statsmodels' UnobservedComponents at its defaults
    (level, trend, seasonal off: "Specified model does not contain a stochastic element; irregular component added"),
    with its one state that does nothing (design 0, transition 0, no noise: "we can still estimate the model with just
    the irregular component, just need to have one state that does nothing"). Its likelihood needs no filter and its
    maximum is closed: s2 = the mean of y_t^2 over the observed steps (the point statsmodels' optimizer converges to);
    llf the sum of the observed steps' Gaussian terms, as a fixed tree; no burn (the state is never observed). The
    smoothed state is closed too (below). Returns 0, or SS_ST_UC_FAILED when no step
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
