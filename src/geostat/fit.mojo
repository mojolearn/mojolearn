# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The weighted least-squares fit of a variogram model to binned semivariances (lane nf-kriging, 2026-12-01).

WHERE IT RUNS (lane cov-nf-d, 2026-12-01; was a host finish in every column). `fit_item` is ONE body over raw
words (inputs, a workspace of `fit_words(nl)` words, the three parameters and the status words): the device runs it
in one thread of `k_fit` / `k_expfit_fit` (geostat/device.mojo), the host column in `fit_host` / `expfit_host`
(geostat/run.mojo). A single fit is one thread (its iterations are sequential by nature); a kriging object's fit
follows the device's pair pass on the device with no download between. Same statements on every column, every one a
pinned spelling (geostat/items.mojo), so every machine returns the same parameters. The arithmetic is the former
List form's, statement for statement: bits unchanged. Lane oracle-3 (2026-12-05) added the scaling memory and the
bound hold to the schedule below (bits change on every column): without them a fit whose psill reached 0 stopped on a
singular system 6.9 times above SciPy's optimum, and one with two parameters on their bounds crept by clipped steps
until the decrease test stopped it 3 % above (checks/oracle_fixtures/geostat/OrdinaryKriging.oracle fit_exponential).

THE OBJECTIVE (PyKrige's): residual r_i = w_i (gamma(h_i; theta) - s_i) with theta = (psill, range, nugget),
w_i = 1 or PyKrige's logistic weights (`weight=True`) or the caller's weights; loss 'linear' sums r_i^2, loss
'soft_l1' sums 2 (sqrt(1 + r_i^2) - 1) (scipy's soft_l1 at f_scale 1, PyKrige's default). Bounds and starting point
are PyKrige's: theta0 = (max s - min s, max h / 4, min s), lower (0, 0, 0) (the range's lower bound is
max h * 2^-20, so a range is never 0), upper (10 max s, max h, max s). 'hole-effect' is fitted the same way. 'linear'
fits (slope, nugget) from ((max s - min s) / (max h - min h), min s) and 'power' (scale, exponent, nugget) from the
same slope, 1.1 and min s, the exponent within [0.001, 1.999] (PyKrige's); a slope or scale has no upper bound there,
so the Jacobian's step of it is taken from max(start, max s / max h) in the place of its bound (gamma is linear in it).

THE SCHEDULE (pinned; scipy's trust-region-reflective is not reproduced, so the parameters can differ from
PyKrige's in their last digits or where the objective is flat):
  Levenberg-Marquardt on the free parameters, at most GEO_FIT_MAX_ITER iterations (# driver-loop: over iterations):
  * Jacobian by forward differences with step 2^-10 max(|theta_j|, upper_j) (a backward step where the forward
    step leaves the upper bound);
  * soft_l1 by iteratively reweighted least squares: each row of J and r weighted by (1 + r_i^2)^-1/4;
  * the step solves (J^T J + lambda D) delta = -J^T r by the tree-fold Cholesky (`small_chol`), D the largest
    diag(J^T J) of every iteration so far, 1 while that is 0 (MINPACK's scaling: a column that vanishes at a bound,
    the range's when the psill reaches 0, keeps its damping and the system stays solvable); a parameter on a bound whose descent
    direction leaves the box is held there for the step (its row and column of the system the identity, its
    right side 0), so the step is the free parameters' own; then theta + delta is clipped to the bounds;
  * ACCEPT when the new objective is strictly smaller (a tie rejects); lambda /10 on accept (floor 2^-20), x10 on
    reject or a failed factor;
  * STOP (converged) on an accepted step whose decrease is <= 2^-20 F or whose largest relative move is
    <= 2^-20; or when lambda exceeds 2^30 (no decrease is possible: converged at a stationary point); or after the
    last iteration (not converged).
"""
from geostat.items import (
    FP, LP, gadd, gsub, gmul, gdiv, gsqrt, gexp, gabs, gfma, tree_sum, tree_dot, small_chol, small_fwd, small_bwd,
    model_gamma, MODEL_NUGGET, MODEL_LINEAR, MODEL_POWER, models_of, MODELS_COVARIANCE, MODELS_MATERN, MODELS_PERIODIC,
    MODELS_UNBOUNDED,
)

comptime GEO_FIT_MAX_ITER = 200
comptime GEO_LOSS_LINEAR = 0
comptime GEO_LOSS_SOFT_L1 = 1

#: the lag weights of a fit: all 1, PyKrige's logistic weights (`weight=True`), or the caller's words
comptime GEO_W_ONES = 0
comptime GEO_W_LOGISTIC = 1
comptime GEO_W_GIVEN = 2

#: the status word of a fit: done, no lag, no lag above 0
comptime GEO_FIT_OK = 0
comptime GEO_FIT_NO_LAG = 1
comptime GEO_FIT_NO_POSITIVE_LAG = 2

#: 2^-20, 2^-10, 2^30 and 2^-20 again as the lambda floor
comptime _TOL = Float32(9.5367431640625e-07)
comptime _STEP = Float32(0.0009765625)
comptime _LAM_MAX = Float32(1073741824.0)
comptime _LAM_MIN = Float32(9.5367431640625e-07)


@always_inline
def fit_words(nl: Int) -> Int:
    """Workspace words of one fit of nl lags: r, tmp, the weighted Jacobian (3 nl), sr, the weights (nl each), the
    normal matrix (9), the gradient, trial, theta, lower and upper bounds and the damping scale (3 each)."""
    return 7 * nl + 27


@always_inline
def pykrige_weights_item(lags: FP, nl: Int, w: FP):
    """PyKrige's logistic lag weights (`weight=True`) into w: 1 / (1 + exp(-k (x0 - h))) with drange = max h - min
    h, k = 2.1972 / (0.1 drange), x0 = 0.7 drange + min h, normalised to sum 1 (the tree fold)."""
    var lo = lags.unsafe_load(0)
    var hi = lags.unsafe_load(0)
    for i in range(nl):
        if lags.unsafe_load(i) < lo:
            lo = lags.unsafe_load(i)
        if lags.unsafe_load(i) > hi:
            hi = lags.unsafe_load(i)
    var drange = gsub(hi, lo)
    if not (drange > Float32(0.0)):
        for i in range(nl):
            w.unsafe_store(i, gdiv(Float32(1.0), Float32(nl)))
        return
    var k = gdiv(Float32(2.1972), gmul(Float32(0.1), drange))
    var x0 = gfma(Float32(0.7), drange, lo)
    for i in range(nl):
        w.unsafe_store(i, gdiv(Float32(1.0), gadd(Float32(1.0), gexp(-gmul(k, gsub(x0, lags.unsafe_load(i)))))))
    var total = tree_sum(w, 0, 1, nl)
    for i in range(nl):
        w.unsafe_store(i, gdiv(w.unsafe_load(i), total))


@always_inline
def _residuals[models: Int](kind: Int, nu: Int, th: FP, lags: FP, sv: FP, w: FP, r: FP, nl: Int):
    for i in range(nl):
        r.unsafe_store(i, gmul(w.unsafe_load(i), gsub(model_gamma[models](
            kind, nu, th.unsafe_load(0), th.unsafe_load(1), th.unsafe_load(2), lags.unsafe_load(i)),
            sv.unsafe_load(i))))


@always_inline
def _objective(loss: Int, r: FP, tmp: FP, nl: Int) -> Float32:
    """Sum of rho(r_i^2) by the tree fold."""
    for i in range(nl):
        var z = gmul(r.unsafe_load(i), r.unsafe_load(i))
        if loss == GEO_LOSS_SOFT_L1:
            tmp.unsafe_store(i, gmul(Float32(2.0), gsub(gsqrt(gadd(Float32(1.0), z)), Float32(1.0))))
        else:
            tmp.unsafe_store(i, z)
    return tree_sum(tmp, 0, 1, nl)


@always_inline
def _clip(v: Float32, lo: Float32, hi: Float32) -> Float32:
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v


@always_inline
def _free(q: Int, p: Int) -> Int:
    """The parameter index of free parameter q: (psill, range, nugget), (slope, nugget) (p = 2: 'linear'), or the
    nugget alone (p = 1)."""
    if p == 3:
        return q
    return 2 if p == 1 else 2 * q


@always_inline
def fit_item[models: Int](
    kind: Int, nu: Int, nl: Int, lags: FP, sv: FP, wgiven: FP, wmode: Int, loss: Int, ws: FP, theta_out: FP,
    stat: LP):
    """Fit (psill, range, nugget) of model `kind` (of the sort `models`, geostat/items.mojo `models_of`) to the
    semivariances `sv` at lags `lags` (module docstring) into theta_out; stat[0] the status (GEO_FIT_*), stat[1] the iterations, stat[2] 1 when the stopping test held. The
    pure nugget model fits the nugget alone (psill 0, range 1); 'linear' the slope and the nugget (range 1), 'power'
    the scale, the exponent (in the range's place) and the nugget. `ws` holds fit_words(nl) words."""
    stat.unsafe_store(1, Int64(0))
    stat.unsafe_store(2, Int64(0))
    if nl < 1:
        stat.unsafe_store(0, Int64(GEO_FIT_NO_LAG))
        return
    var r = ws
    var tmp = ws.unsafe_offset(nl)
    var sj = ws.unsafe_offset(2 * nl)  # column-major J rows weighted: sj[a nl + i]
    var sr = ws.unsafe_offset(5 * nl)
    var w = ws.unsafe_offset(6 * nl)
    var a = ws.unsafe_offset(7 * nl)
    var g = a.unsafe_offset(9)
    var trial = g.unsafe_offset(3)
    var theta = trial.unsafe_offset(3)
    var lo = theta.unsafe_offset(3)
    var hi = lo.unsafe_offset(3)
    var dmax = hi.unsafe_offset(3)  # the damping scale: the largest diag(J^T J) of every iteration so far
    if wmode == GEO_W_GIVEN:
        for i in range(nl):
            w.unsafe_store(i, wgiven.unsafe_load(i))
    elif wmode == GEO_W_LOGISTIC:
        pykrige_weights_item(lags, nl, w)
    else:
        for i in range(nl):
            w.unsafe_store(i, Float32(1.0))
    var smin = sv.unsafe_load(0)
    var smax = sv.unsafe_load(0)
    var hmax = lags.unsafe_load(0)
    var hmin = hmax
    for i in range(nl):
        if sv.unsafe_load(i) < smin:
            smin = sv.unsafe_load(i)
        if sv.unsafe_load(i) > smax:
            smax = sv.unsafe_load(i)
        if lags.unsafe_load(i) > hmax:
            hmax = lags.unsafe_load(i)
        if lags.unsafe_load(i) < hmin:
            hmin = lags.unsafe_load(i)
    if not (hmax > Float32(0.0)):
        stat.unsafe_store(0, Int64(GEO_FIT_NO_POSITIVE_LAG))
        return
    theta.unsafe_store(0, gsub(smax, smin))
    theta.unsafe_store(1, gmul(Float32(0.25), hmax))
    theta.unsafe_store(2, smin)
    lo.unsafe_store(0, Float32(0.0))
    lo.unsafe_store(1, gmul(hmax, _TOL))
    lo.unsafe_store(2, Float32(0.0))
    hi.unsafe_store(0, gmul(Float32(10.0), smax))
    hi.unsafe_store(1, hmax)
    hi.unsafe_store(2, smax)
    var p = 3
    if kind == MODEL_NUGGET:
        theta.unsafe_store(0, Float32(0.0))
        theta.unsafe_store(1, Float32(1.0))
        p = 1
    var step0 = Float32(0.0)  # the Jacobian step's scale of parameter 0: its upper bound where it has one (below)
    if kind >= MODEL_LINEAR:
        var slope = gdiv(smax, hmax)
        step0 = slope
        if hmax > hmin:  # one lag has no slope of its own: the line through the origin
            slope = gdiv(gsub(smax, smin), gsub(hmax, hmin))
        if slope > step0:
            step0 = slope
        if not (step0 > Float32(0.0)):
            step0 = Float32(1.0)
        theta.unsafe_store(0, slope)
        hi.unsafe_store(0, Float32(3.0e38))
        theta.unsafe_store(1, Float32(1.0))
        lo.unsafe_store(1, Float32(0.001))
        hi.unsafe_store(1, Float32(1.999))
        if kind == MODEL_POWER:
            theta.unsafe_store(1, Float32(1.1))
        else:
            p = 2
    for j in range(3):
        if not (hi.unsafe_load(j) > lo.unsafe_load(j)):
            hi.unsafe_store(j, gadd(lo.unsafe_load(j), Float32(1.0)))
        theta.unsafe_store(j, _clip(theta.unsafe_load(j), lo.unsafe_load(j), hi.unsafe_load(j)))
    if kind < MODEL_LINEAR:
        step0 = hi.unsafe_load(0)
    for i in range(p * p):
        a.unsafe_store(i, Float32(0.0))
    for jj in range(3):
        trial.unsafe_store(jj, theta.unsafe_load(jj))
        dmax.unsafe_store(jj, Float32(0.0))
    _residuals[models](kind, nu, theta, lags, sv, w, r, nl)
    var f = _objective(loss, r, tmp, nl)
    var lam = Float32(0.001)
    var converged = False
    var it = 0
    while it < GEO_FIT_MAX_ITER:  # driver-loop: over Levenberg-Marquardt iterations
        it += 1
        # the IRLS row weights of this iterate
        for i in range(nl):
            var s = Float32(1.0)
            var ri = r.unsafe_load(i)
            if loss == GEO_LOSS_SOFT_L1:
                s = gsqrt(gdiv(Float32(1.0), gsqrt(gadd(Float32(1.0), gmul(ri, ri)))))
            sr.unsafe_store(i, gmul(s, ri))
            tmp.unsafe_store(i, s)
        # forward-difference Jacobian, weighted rows
        for q in range(p):
            var j = _free(q, p)
            var tj = theta.unsafe_load(j)
            var scale = gabs(tj)
            var top = step0 if j == 0 else hi.unsafe_load(j)
            if top > scale:
                scale = top
            var step = gmul(_STEP, scale)
            var moved = gadd(tj, step)
            if moved > hi.unsafe_load(j):
                moved = gsub(tj, step)
            var dstep = gsub(moved, tj)
            for jj in range(3):
                trial.unsafe_store(jj, theta.unsafe_load(jj))
            trial.unsafe_store(j, moved)
            for i in range(nl):
                var hl = lags.unsafe_load(i)
                var gm = model_gamma[models](
                    kind, nu, trial.unsafe_load(0), trial.unsafe_load(1), trial.unsafe_load(2), hl)
                var g0 = model_gamma[models](
                    kind, nu, theta.unsafe_load(0), theta.unsafe_load(1), theta.unsafe_load(2), hl)
                var dj = gdiv(gmul(w.unsafe_load(i), gsub(gm, g0)), dstep)
                sj.unsafe_store(q * nl + i, gmul(tmp.unsafe_load(i), dj))
        for q in range(p):
            for q2 in range(p):
                a.unsafe_store(q * p + q2, tree_dot(sj, q * nl, 1, sj, q2 * nl, 1, nl))
            g.unsafe_store(q, -tree_dot(sj, q * nl, 1, sr, 0, 1, nl))
        for q in range(p):
            var dq = a.unsafe_load(q * p + q)
            if dq > dmax.unsafe_load(q):
                dmax.unsafe_store(q, dq)
            # MINPACK lmder: a scale still 0 (a column zero at every iterate so far: the range's when the fit starts
            # at psill 0) is 1, so the damped system is solvable and that parameter's step is 0 (audit-o3: with 0
            # the factor failed at every lambda and the fit stopped "converged" at lambda 2^30 without a step)
            var dd = dmax.unsafe_load(q)
            if dd == Float32(0.0):
                dd = Float32(1.0)
            a.unsafe_store(q * p + q, gfma(lam, dd, dq))
        for q in range(p):  # hold a parameter on a bound whose descent direction g leaves the box
            var j = _free(q, p)
            var tj = theta.unsafe_load(j)
            var gq = g.unsafe_load(q)
            if (tj <= lo.unsafe_load(j) and gq < Float32(0.0)) or (tj >= hi.unsafe_load(j) and gq > Float32(0.0)):
                for q2 in range(p):
                    a.unsafe_store(q * p + q2, Float32(0.0))
                    a.unsafe_store(q2 * p + q, Float32(0.0))
                a.unsafe_store(q * p + q, Float32(1.0))
                g.unsafe_store(q, Float32(0.0))
        var info = small_chol(a, 0, p)
        if info != 0:
            lam = gmul(lam, Float32(10.0))
            if lam > _LAM_MAX:
                converged = True
                break
            continue
        small_fwd(a, 0, p, g, 0, 1)
        small_bwd(a, 0, p, g, 0, 1)
        for jj in range(3):
            trial.unsafe_store(jj, theta.unsafe_load(jj))
        for q in range(p):
            var j = _free(q, p)
            trial.unsafe_store(j, _clip(gadd(theta.unsafe_load(j), g.unsafe_load(q)), lo.unsafe_load(j),
                                        hi.unsafe_load(j)))
        _residuals[models](kind, nu, trial, lags, sv, w, tmp, nl)
        for i in range(nl):
            sr.unsafe_store(i, tmp.unsafe_load(i))
        var f_new = _objective(loss, sr, tmp, nl)
        if f_new < f:
            var move = Float32(0.0)
            for q in range(p):
                var j = _free(q, p)
                var rel = gdiv(gabs(gsub(trial.unsafe_load(j), theta.unsafe_load(j))),
                               gadd(gabs(theta.unsafe_load(j)), _TOL))
                if rel > move:
                    move = rel
            var drop = gsub(f, f_new)
            for jj in range(3):
                theta.unsafe_store(jj, trial.unsafe_load(jj))
            _residuals[models](kind, nu, theta, lags, sv, w, r, nl)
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
            a.unsafe_store(i, Float32(0.0))
    for jj in range(3):
        theta_out.unsafe_store(jj, theta.unsafe_load(jj))
    stat.unsafe_store(0, Int64(GEO_FIT_OK))
    stat.unsafe_store(1, Int64(it))
    stat.unsafe_store(2, Int64(1) if converged else Int64(0))


struct VarioFit(Movable):
    """The fitted parameters (psill, range, nugget), the iterations run and whether the stopping test held (the
    native check's view of one host `fit_item`)."""
    var theta: List[Float32]
    var iterations: Int
    var converged: Bool

    def __init__(out self, var theta: List[Float32], iterations: Int, converged: Bool):
        self.theta = theta^
        self.iterations = iterations
        self.converged = converged


def fit_variogram(
    kind: Int, nu: Int, lags: List[Float32], sv: List[Float32], w: List[Float32], loss: Int,
) raises -> VarioFit:
    """One host `fit_item` with the caller's weights (geostat/checks/geostat_suite.mojo)."""
    var nl = len(lags)
    var ws = List[Float32](length=fit_words(max(nl, 1)), fill=Float32(0.0))
    var theta = List[Float32](length=3, fill=Float32(0.0))
    var stat = List[Int64](length=3, fill=Int64(0))
    var p_lags = FP(unsafe_from_address=Int(lags.unsafe_ptr()))
    var p_sv = FP(unsafe_from_address=Int(sv.unsafe_ptr()))
    var p_w = FP(unsafe_from_address=Int(w.unsafe_ptr()))
    var p_ws = FP(unsafe_from_address=Int(ws.unsafe_ptr()))
    var p_theta = FP(unsafe_from_address=Int(theta.unsafe_ptr()))
    var p_stat = LP(unsafe_from_address=Int(stat.unsafe_ptr()))
    var models = models_of(kind, nu)
    if models == MODELS_UNBOUNDED:
        fit_item[MODELS_UNBOUNDED](kind, nu, nl, p_lags, p_sv, p_w, GEO_W_GIVEN, loss, p_ws, p_theta, p_stat)
    elif models == MODELS_PERIODIC:
        fit_item[MODELS_PERIODIC](kind, nu, nl, p_lags, p_sv, p_w, GEO_W_GIVEN, loss, p_ws, p_theta, p_stat)
    elif models == MODELS_MATERN:
        fit_item[MODELS_MATERN](kind, nu, nl, p_lags, p_sv, p_w, GEO_W_GIVEN, loss, p_ws, p_theta, p_stat)
    else:
        fit_item[MODELS_COVARIANCE](kind, nu, nl, p_lags, p_sv, p_w, GEO_W_GIVEN, loss, p_ws, p_theta, p_stat)
    if stat[0] == Int64(GEO_FIT_NO_LAG):
        raise Error("ValueError: the variogram fit needs at least one lag with pairs")
    if stat[0] == Int64(GEO_FIT_NO_POSITIVE_LAG):
        raise Error("ValueError: the variogram fit needs a lag above 0")
    var res = VarioFit(theta^, Int(stat[1]), stat[2] != Int64(0))
    _ = len(ws)
    _ = len(lags)
    _ = len(sv)
    _ = len(w)
    return res^
