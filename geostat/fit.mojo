# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The weighted least-squares fit of a variogram model to binned semivariances (lane nf-kriging, 2026-12-01).

WHERE IT RUNS. On the host, in every column: its input is the binned variogram (tens of lags, the output of the
pair pass, which runs on the device or the host cores), and its work is three parameters. It is the documented
host finish of a variogram fit, like the p x p step of a Newton iteration: no loop over data points. The GPU column
and the CPU column hand it the same words (the bins are the same words on every column) and it runs the same
statements, every one a pinned spelling (geostat/items.mojo), so every machine returns the same parameters.

THE OBJECTIVE (PyKrige's): residual r_i = w_i (gamma(h_i; theta) - s_i) with theta = (psill, range, nugget),
w_i = 1 or PyKrige's logistic weights (`weight=True`) or the caller's weights; loss 'linear' sums r_i^2, loss
'soft_l1' sums 2 (sqrt(1 + r_i^2) - 1) (scipy's soft_l1 at f_scale 1, PyKrige's default). Bounds and starting point
are PyKrige's: theta0 = (max s - min s, max h / 4, min s), lower (0, 0, 0) (the range's lower bound is
max h * 2^-20, so a range is never 0), upper (10 max s, max h, max s).

THE SCHEDULE (pinned; scipy's trust-region-reflective is not reproduced, so the parameters can differ from
PyKrige's in their last digits or where the objective is flat):
  Levenberg-Marquardt on the free parameters, at most GEO_FIT_MAX_ITER iterations (# driver-loop: over iterations):
  * Jacobian by forward differences with step 2^-10 max(|theta_j|, upper_j) (a backward step where the forward
    step leaves the upper bound);
  * soft_l1 by iteratively reweighted least squares: each row of J and r weighted by (1 + r_i^2)^-1/4;
  * the step solves (J^T J + lambda diag(J^T J)) delta = -J^T r by the tree-fold Cholesky (`small_chol`), then
    theta + delta is clipped to the bounds;
  * ACCEPT when the new objective is strictly smaller (a tie rejects); lambda /10 on accept (floor 2^-20), x10 on
    reject or a failed factor;
  * STOP (converged) on an accepted step whose decrease is <= 2^-20 F or whose largest relative move is
    <= 2^-20; or when lambda exceeds 2^30 (no decrease is possible: converged at a stationary point); or after the
    last iteration (not converged).
"""
from geostat.items import (
    FP, gadd, gsub, gmul, gdiv, gsqrt, gexp, gabs, gfma, tree_sum, tree_dot, small_chol, small_fwd, small_bwd,
    model_gamma, MODEL_NUGGET,
)

comptime GEO_FIT_MAX_ITER = 200
comptime GEO_LOSS_LINEAR = 0
comptime GEO_LOSS_SOFT_L1 = 1

#: 2^-20, 2^-10, 2^30 and 2^-20 again as the lambda floor
comptime _TOL = Float32(9.5367431640625e-07)
comptime _STEP = Float32(0.0009765625)
comptime _LAM_MAX = Float32(1073741824.0)
comptime _LAM_MIN = Float32(9.5367431640625e-07)


struct VarioFit(Movable):
    """The fitted parameters (psill, range, nugget), the iterations run and whether the stopping test held."""
    var theta: List[Float32]
    var iterations: Int
    var converged: Bool

    def __init__(out self, var theta: List[Float32], iterations: Int, converged: Bool):
        self.theta = theta^
        self.iterations = iterations
        self.converged = converged


@always_inline
def _p(values: List[Float32]) -> FP:
    return FP(unsafe_from_address=Int(values.unsafe_ptr()))


def pykrige_weights(lags: List[Float32]) -> List[Float32]:
    """PyKrige's logistic lag weights (`weight=True`): 1 / (1 + exp(-k (x0 - h))) with drange = max h - min h,
    k = 2.1972 / (0.1 drange), x0 = 0.7 drange + min h, normalised to sum 1 (the tree fold)."""
    var nl = len(lags)
    var lo = lags[0]
    var hi = lags[0]
    for i in range(nl):
        if lags[i] < lo:
            lo = lags[i]
        if lags[i] > hi:
            hi = lags[i]
    var drange = gsub(hi, lo)
    var w = List[Float32](length=nl, fill=Float32(1.0))
    if not (drange > Float32(0.0)):
        for i in range(nl):
            w[i] = gdiv(Float32(1.0), Float32(nl))
        return w^
    var k = gdiv(Float32(2.1972), gmul(Float32(0.1), drange))
    var x0 = gfma(Float32(0.7), drange, lo)
    for i in range(nl):
        w[i] = gdiv(Float32(1.0), gadd(Float32(1.0), gexp(-gmul(k, gsub(x0, lags[i])))))
    var total = tree_sum(_p(w), 0, 1, nl)
    for i in range(nl):
        w[i] = gdiv(w[i], total)
    return w^


def _residuals(kind: Int, nu: Int, theta: List[Float32], lags: List[Float32], sv: List[Float32],
               w: List[Float32], mut r: List[Float32]):
    for i in range(len(lags)):
        r[i] = gmul(w[i], gsub(model_gamma(kind, nu, theta[0], theta[1], theta[2], lags[i]), sv[i]))


def _objective(loss: Int, r: List[Float32], mut tmp: List[Float32]) -> Float32:
    """Sum of rho(r_i^2) by the tree fold."""
    var nl = len(r)
    for i in range(nl):
        var z = gmul(r[i], r[i])
        if loss == GEO_LOSS_SOFT_L1:
            tmp[i] = gmul(Float32(2.0), gsub(gsqrt(gadd(Float32(1.0), z)), Float32(1.0)))
        else:
            tmp[i] = z
    return tree_sum(_p(tmp), 0, 1, nl)


def _clip(v: Float32, lo: Float32, hi: Float32) -> Float32:
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v


def fit_variogram(
    kind: Int, nu: Int, lags: List[Float32], sv: List[Float32], w: List[Float32], loss: Int,
) raises -> VarioFit:
    """Fit (psill, range, nugget) of model `kind` to the semivariances `sv` at lags `lags` (module docstring).
    The pure nugget model fits the nugget alone (psill 0, range 1)."""
    var nl = len(lags)
    if nl < 1:
        raise Error("ValueError: the variogram fit needs at least one lag with pairs")
    var smin = sv[0]
    var smax = sv[0]
    var hmax = lags[0]
    for i in range(nl):
        if sv[i] < smin:
            smin = sv[i]
        if sv[i] > smax:
            smax = sv[i]
        if lags[i] > hmax:
            hmax = lags[i]
    if not (hmax > Float32(0.0)):
        raise Error("ValueError: the variogram fit needs a lag above 0")
    var theta: List[Float32] = [gsub(smax, smin), gmul(Float32(0.25), hmax), smin]
    var lo: List[Float32] = [Float32(0.0), gmul(hmax, _TOL), Float32(0.0)]
    var hi: List[Float32] = [gmul(Float32(10.0), smax), hmax, smax]
    var free: List[Int] = [0, 1, 2]
    if kind == MODEL_NUGGET:
        theta[0] = Float32(0.0)
        theta[1] = Float32(1.0)
        free = [2]
    for j in range(3):
        if not (hi[j] > lo[j]):
            hi[j] = gadd(lo[j], Float32(1.0))
        theta[j] = _clip(theta[j], lo[j], hi[j])
    var p = len(free)
    var r = List[Float32](length=nl, fill=Float32(0.0))
    var tmp = List[Float32](length=nl, fill=Float32(0.0))
    var sj = List[Float32](length=nl * p, fill=Float32(0.0))  # column-major J rows weighted: sj[a nl + i]
    var sr = List[Float32](length=nl, fill=Float32(0.0))
    var a = List[Float32](length=p * p, fill=Float32(0.0))
    var g = List[Float32](length=p, fill=Float32(0.0))
    var trial = theta.copy()
    _residuals(kind, nu, theta, lags, sv, w, r)
    var f = _objective(loss, r, tmp)
    var lam = Float32(0.001)
    var converged = False
    var it = 0
    while it < GEO_FIT_MAX_ITER:  # driver-loop: over Levenberg-Marquardt iterations
        it += 1
        # the IRLS row weights of this iterate
        for i in range(nl):
            var s = Float32(1.0)
            if loss == GEO_LOSS_SOFT_L1:
                s = gsqrt(gdiv(Float32(1.0), gsqrt(gadd(Float32(1.0), gmul(r[i], r[i])))))
            sr[i] = gmul(s, r[i])
            tmp[i] = s
        # forward-difference Jacobian, weighted rows
        for q in range(p):
            var j = free[q]
            var scale = gabs(theta[j])
            if hi[j] > scale:
                scale = hi[j]
            var step = gmul(_STEP, scale)
            var moved = gadd(theta[j], step)
            if moved > hi[j]:
                moved = gsub(theta[j], step)
            var dstep = gsub(moved, theta[j])
            for jj in range(3):
                trial[jj] = theta[jj]
            trial[j] = moved
            for i in range(nl):
                var gm = model_gamma(kind, nu, trial[0], trial[1], trial[2], lags[i])
                var g0 = model_gamma(kind, nu, theta[0], theta[1], theta[2], lags[i])
                var dj = gdiv(gmul(w[i], gsub(gm, g0)), dstep)
                sj[q * nl + i] = gmul(tmp[i], dj)
        for q in range(p):
            for q2 in range(p):
                a[q * p + q2] = tree_dot(_p(sj), q * nl, 1, _p(sj), q2 * nl, 1, nl)
            g[q] = -tree_dot(_p(sj), q * nl, 1, _p(sr), 0, 1, nl)
        for q in range(p):
            var dq = a[q * p + q]
            a[q * p + q] = gfma(lam, dq, dq)
        var info = small_chol(_p(a), 0, p)
        if info != 0:
            lam = gmul(lam, Float32(10.0))
            if lam > _LAM_MAX:
                converged = True
                break
            continue
        small_fwd(_p(a), 0, p, _p(g), 0, 1)
        small_bwd(_p(a), 0, p, _p(g), 0, 1)
        for jj in range(3):
            trial[jj] = theta[jj]
        for q in range(p):
            var j = free[q]
            trial[j] = _clip(gadd(theta[j], g[q]), lo[j], hi[j])
        _residuals(kind, nu, trial, lags, sv, w, tmp)
        for i in range(nl):
            sr[i] = tmp[i]
        var f_new = _objective(loss, sr, tmp)
        if f_new < f:
            var move = Float32(0.0)
            for q in range(p):
                var j = free[q]
                var rel = gdiv(gabs(gsub(trial[j], theta[j])), gadd(gabs(theta[j]), _TOL))
                if rel > move:
                    move = rel
            var drop = gsub(f, f_new)
            for jj in range(3):
                theta[jj] = trial[jj]
            _residuals(kind, nu, theta, lags, sv, w, r)
            var done = drop <= gmul(_TOL, f) or move <= _TOL
            f = f_new
            lam = gdiv(lam, Float32(10.0))
            if lam < _LAM_MIN:
                lam = _LAM_MIN
            if done:
                converged = True
                break
        else:
            lam = gmul(lam, Float32(10.0))
            if lam > _LAM_MAX:
                converged = True
                break
        # recompute (a, g) next iteration from the kept theta
        for i in range(p * p):
            a[i] = Float32(0.0)
    return VarioFit(theta^, it, converged)
