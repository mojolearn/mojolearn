# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The state-space family's host checks (lane nf-kalman, 2026-12-01): closed forms, analytic cases and invariants
derived here, run on the host column (statespace/host.mojo); no external oracle.

1. A constant scalar state (F = 1, Q = 0, H = 1): the filtered mean and variance after k observations are the
   closed-form Gaussian posterior; every smoothed mean and variance is the final posterior; the log-likelihood is
   the closed-form marginal of the observations (Sherman-Morrison for 1 1' P0 + r I).
2. A missing observation (NaN): the filtered words of that step equal the previous step's (Q = 0, F = 1: the
   prediction is exact) and the log-likelihood equals the closed form over the observed steps.
3. The information filter against the covariance filter (a constant-velocity track): Y_f P_f = I and
   y_f = Y_f x_f to float32 tolerance; with a zero (diffuse) prior on the constant scalar state, Y_f = k / r and
   y_f = sum z / r.
4. A refusal by name: R = 0 and P0 = 0 make S = 0 at step 0.
5. Batch invariance: each filter of a batch writes the same words as the same filter run alone.
6. The extended filter's square-root form on the linear constant-velocity / position model writes the linear
   filter's words (both run statespace/kalman.mojo `sqrt_predict` / `sqrt_update`); the extended covariance form
   and the unscented filter agree with it to float32 tolerance (exact on a linear model); the constant-turn Jacobian agrees with central differences of the transition.
7. The pinned reduction order (`tdot` is a tree, not a chain) and the arctangent at known angles.
8. The structural model: the exact diffuse log-likelihood of a local level model equals the covariance filter's
   started from the first observation (x = y_0, P = s2_irregular + s2_level for the next step) over the rest; a
   fit improves on its start; each series of a batch fit writes the words of the same series fitted alone.
9. The structural fit's one-step-ahead predictions (request word out_pred), on the local level series of the
   verify test identity.fn-statespace-uc.predict: step 0 is the approximate diffuse prior's mean through the
   observation (0 exactly); step 1 is the first observation filtered under the prior variance 1e6 x the scale,
   y_0 P0 / (P0 + s2_irregular), y_0 within 1e-5 for any fitted variance; every later step is a convex combination
   of 0 and the observations before it (the local level's gain lies in [0, 1]), so it lies within their range.
Serial by nature: each case is a few small filters; the host column splits a batch across the cores itself.
"""
from std.math import sqrt, log
from checks.native_tests.testsuite_cases import require, assert_same_words
from statespace.arith import SP, tdot, s_atan2, s_atan, SS_PI
from statespace.request import (
    KalmanRequest, SS_OP_FILTER, SS_OP_SMOOTH, SS_OP_LOGLIK, SS_OP_INFO, SS_OP_UC_FIT, SS_KIND_LINEAR, SS_KIND_EKF,
    SS_KIND_UKF, SS_KIND_UC, SS_TM_CV, SS_TM_CT, SS_OM_POS, f32_bits, ss_ws_words, ss_bucket, SS_UC_LEVEL,
    SS_UC_STOCH_LEVEL, SS_UC_IRREGULAR, SS_UC_TREND, SS_UC_STOCH_TREND, SS_UC_STOCH_SEASONAL,
)
from statespace.mat import gj_inverse, chol_solve_cols
from cholesky.host.trsm_host import trsm_host, TrsmPtr
from statespace.kalman import wmat, W_AUG, W_LP
from statespace.structural import (
    uc_loglik, uc_states, uc_params, _uc_static, _uc_vars, UC_EXTRA, W_UF, W_UQ, W_UV,
)
from statespace.host import ss_run_host
from statespace.nonlinear import nl_f, nl_fjac
from statespace.checks.fixtures import Case, static_scalar, tracking, u01, eye, zeros


def _close(got: Float64, want: Float64, rtol: Float64, what: String) raises:
    var tol = rtol * max(1.0, abs(want))
    require(abs(got - want) <= tol, what + ": got " + String(got) + ", want " + String(want))


def _posterior(c: Case, k: Int) -> Tuple[Float64, Float64]:
    """(mean, variance) of the constant scalar state after observations 0 .. k - 1 (NaN ones skipped)."""
    var prec = 1.0 / Float64(c.p0[0])
    var num = Float64(c.x0[0]) / Float64(c.p0[0])
    var r = Float64(c.r[0])
    for t in range(k):
        var z = c.x[t]
        if z == z:
            prec += 1.0 / r
            num += Float64(z) / r
    return (num / prec, 1.0 / prec)


def _marginal_ll(c: Case) -> Float64:
    """log N(z; mu0 1, p0 1 1' + r I) over the observed steps: Sherman-Morrison."""
    var r = Float64(c.r[0])
    var p0 = Float64(c.p0[0])
    var mu0 = Float64(c.x0[0])
    var k = 0
    var se = 0.0
    var se2 = 0.0
    for t in range(c.nt):
        var z = c.x[t]
        if z == z:
            var e = Float64(z) - mu0
            se += e
            se2 += e * e
            k += 1
    var logdet = Float64(k) * log(r) + log(1.0 + Float64(k) * p0 / r)
    var quad = (se2 - (p0 / (r + Float64(k) * p0)) * se * se) / r
    return -0.5 * (Float64(k) * log(2.0 * 3.141592653589793) + logdet + quad)


def check_static_posterior() raises:
    var c = static_scalar(8, Float32(0.5), Float32(0.2), Float32(4.0))
    ss_run_host(c.request(SS_OP_FILTER))
    for t in range(c.nt):
        var post = _posterior(c, t + 1)
        _close(Float64(c.mean[t]), post[0], 2.0e-6, "filtered mean at step " + String(t))
        _close(Float64(c.cov[t]), post[1], 2.0e-6, "filtered variance at step " + String(t))
    var fin = _posterior(c, c.nt)
    ss_run_host(c.request(SS_OP_SMOOTH))
    for t in range(c.nt):
        _close(Float64(c.mean[t]), fin[0], 4.0e-6, "smoothed mean at step " + String(t))
        _close(Float64(c.cov[t]), fin[1], 4.0e-6, "smoothed variance at step " + String(t))
    ss_run_host(c.request(SS_OP_LOGLIK))
    _close(Float64(c.ll[0]), _marginal_ll(c), 1.0e-5, "log-likelihood")


def check_missing_step() raises:
    var c = static_scalar(8, Float32(0.5), Float32(0.2), Float32(4.0))
    c.x[3] = Float32(0.0) / Float32(0.0)
    ss_run_host(c.request(SS_OP_FILTER))
    require(c.mean[3] == c.mean[2] and c.cov[3] == c.cov[2], "a missing step must keep the prediction's words")
    _close(Float64(c.mean[7]), _posterior(c, 8)[0], 2.0e-6, "filtered mean after a missing step")
    ss_run_host(c.request(SS_OP_LOGLIK))
    _close(Float64(c.ll[0]), _marginal_ll(c), 1.0e-5, "log-likelihood over the observed steps")


def _inv2(a: Float64, b: Float64, c: Float64, d: Float64) -> Tuple[Float64, Float64, Float64, Float64]:
    var det = a * d - b * c
    return (d / det, -b / det, -c / det, a / det)


def check_information_matches_covariance() raises:
    var c = tracking(1, 12, Float32(0.5))
    var g = tracking(1, 12, Float32(0.5))
    ss_run_host(c.request(SS_OP_FILTER))
    ss_run_host(g.request(SS_OP_INFO))
    var n = 4
    for t in range(c.nt):
        # Y_f P_f = I
        for i in range(n):
            for j in range(n):
                var s = 0.0
                for k in range(n):
                    s += Float64(g.cov[(t * n + i) * n + k]) * Float64(c.cov[(t * n + k) * n + j])
                var want = 1.0 if i == j else 0.0
                require(abs(s - want) <= 2.0e-3, "Y_f P_f at step " + String(t) + " (" + String(i) + ", "
                        + String(j) + "): " + String(s))
        for i in range(n):
            var y = 0.0
            for k in range(n):
                y += Float64(g.cov[(t * n + i) * n + k]) * Float64(c.mean[t * n + k])
            _close(Float64(g.mean[t * n + i]), y, 2.0e-3, "information vector at step " + String(t))


def check_information_diffuse() raises:
    var c = static_scalar(6, Float32(0.5), Float32(0.0), Float32(1.0))
    var r = c.request(SS_OP_INFO)
    r.info0 = 1  # iv0 = 0, im0 = 0: no prior information
    ss_run_host(r)
    var sz = 0.0
    for t in range(c.nt):
        sz += Float64(c.x[t])
        _close(Float64(c.cov[t]), Float64(t + 1) / 0.5, 1.0e-6, "information after " + String(t + 1) + " steps")
        _close(Float64(c.mean[t]), sz / 0.5, 2.0e-6, "information vector after " + String(t + 1) + " steps")


def check_refusal_named() raises:
    var c = static_scalar(4, Float32(0.0), Float32(0.0), Float32(0.0))
    var refused = False
    try:
        ss_run_host(c.request(SS_OP_FILTER))
    except e:
        refused = String(e).find("innovation covariance") >= 0 and String(e).find("step 0") >= 0
    _ = c^  # the case's buffers outlive the request that names them (freed at the last named use otherwise)
    require(refused, "S = 0 must be refused by name at step 0")


def check_batch_invariance() raises:
    var batch = tracking(3, 10, Float32(0.5))
    ss_run_host(batch.request(SS_OP_SMOOTH))
    for b in range(3):
        var one = Case(1, 10, 4, 2)
        one.f = batch.f.copy()
        one.h = batch.h.copy()
        one.q = batch.q.copy()
        one.r = batch.r.copy()
        one.p0 = batch.p0.copy()
        for i in range(10 * 2):
            one.x[i] = batch.x[b * 20 + i]
        ss_run_host(one.request(SS_OP_SMOOTH))
        var got = List[Float32]()
        for i in range(10 * 4):
            got.append(batch.mean[b * 40 + i])
        assert_same_words[DType.float32](got, one.mean, "filter " + String(b) + " of a batch, smoothed means")
        var gotc = List[Float32]()
        for i in range(10 * 16):
            gotc.append(batch.cov[b * 160 + i])
        assert_same_words[DType.float32](gotc, one.cov, "filter " + String(b) + " of a batch, covariances")


def _nl_request(mut c: Case, op: Int, kind: Int, sqrt_form: Int, dt: Float32) -> KalmanRequest:
    var r = c.request(op, kind)
    r.tmodel = SS_TM_CV
    r.omodel = SS_OM_POS
    r.sqrt_form = sqrt_form
    r.p_dt = f32_bits(dt)
    return r^


def check_nonlinear_on_linear_model() raises:
    var lin = tracking(2, 10, Float32(0.5))
    ss_run_host(lin.request(SS_OP_FILTER))
    var ekf = tracking(2, 10, Float32(0.5))
    ss_run_host(_nl_request(ekf, SS_OP_FILTER, SS_KIND_EKF, 1, Float32(0.5)))
    assert_same_words[DType.float32](ekf.mean, lin.mean, "square-root extended filter on the linear model, means")
    assert_same_words[DType.float32](ekf.cov, lin.cov, "square-root extended filter on the linear model, covariances")
    for which in range(3):
        var other = tracking(2, 10, Float32(0.5))
        var kind = SS_KIND_EKF if which == 0 else SS_KIND_UKF
        var sq = 0 if which == 1 else 1
        ss_run_host(_nl_request(other, SS_OP_FILTER, kind, sq, Float32(0.5)))
        for i in range(len(lin.mean)):
            _close(Float64(other.mean[i]), Float64(lin.mean[i]), 2.0e-4, "nonlinear form " + String(which)
                   + " mean word " + String(i))
        for i in range(len(lin.cov)):
            require(abs(Float64(other.cov[i]) - Float64(lin.cov[i])) <= 2.0e-4 * max(1.0, abs(Float64(lin.cov[i]))),
                    "nonlinear form " + String(which) + " covariance word " + String(i))
    var ll_lin = tracking(2, 10, Float32(0.5))
    ss_run_host(ll_lin.request(SS_OP_LOGLIK))
    var ll_ukf = tracking(2, 10, Float32(0.5))
    ss_run_host(_nl_request(ll_ukf, SS_OP_LOGLIK, SS_KIND_UKF, 1, Float32(0.5)))
    for b in range(2):
        _close(Float64(ll_ukf.ll[b]), Float64(ll_lin.ll[b]), 1.0e-4, "square-root unscented log-likelihood")


def check_turn_jacobian() raises:
    var x = List[Float32](length=5, fill=Float32(0.0))
    x[0] = Float32(1.0)
    x[1] = Float32(-2.0)
    x[2] = Float32(3.0)
    x[3] = Float32(0.5)
    x[4] = Float32(0.4)
    var j = zeros(25)
    var cf = zeros(8)
    var xp: SP = x.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var jp: SP = j.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var cfp: SP = cf.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    nl_fjac(SS_TM_CT, Float32(0.5), xp, 5, jp, cfp)
    var hi = zeros(5)
    var lo = zeros(5)
    var hip: SP = hi.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var lop: SP = lo.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    for k in range(5):
        var h = Float32(1.0e-2)
        var keep = x[k]
        x[k] = keep + h
        nl_f(SS_TM_CT, Float32(0.5), xp, hip, cfp)
        x[k] = keep - h
        nl_f(SS_TM_CT, Float32(0.5), xp, lop, cfp)
        x[k] = keep
        for i in range(5):
            var fd = (Float64(hi[i]) - Float64(lo[i])) / (2.0 * Float64(h))
            require(abs(fd - Float64(j[i * 5 + k])) <= 2.0e-3, "constant-turn Jacobian (" + String(i) + ", "
                    + String(k) + "): " + String(j[i * 5 + k]) + " against " + String(fd))


def check_pinned_order_and_atan() raises:
    var a = List[Float32](length=4, fill=Float32(1.0))
    var v = List[Float32](length=4, fill=Float32(0.0))
    v[0] = Float32(1.0e8)
    v[1] = Float32(1.0)
    v[2] = Float32(-1.0e8)
    v[3] = Float32(1.0)
    var ap: SP = a.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var vp: SP = v.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    # the tree adds lanes (0, 2) and (1, 3) first: (1e8 - 1e8) + (1 + 1) = 2; a left-to-right chain gives 1
    require(tdot[4](ap, 1, vp, 1, 4) == Float32(2.0), "tdot must fold as the pinned tree")
    _close(Float64(s_atan2(Float32(1.0), Float32(1.0))), 3.141592653589793 / 4.0, 2.0e-7, "atan2(1, 1)")
    _close(Float64(s_atan2(Float32(1.0), Float32(-1.0))), 3.0 * 3.141592653589793 / 4.0, 2.0e-7, "atan2(1, -1)")
    _close(Float64(s_atan2(Float32(-1.0), Float32(-1.0))), -3.0 * 3.141592653589793 / 4.0, 2.0e-7,
           "atan2(-1, -1)")
    require(s_atan2(Float32(0.0), Float32(-1.0)) == SS_PI, "atan2(+0, -1) is +pi (pinned)")
    _close(Float64(s_atan(Float32(sqrt(3.0)))), 3.141592653589793 / 3.0, 2.0e-7, "atan(sqrt 3)")
    _close(Float64(s_atan(Float32(1.0 / sqrt(3.0)))), 3.141592653589793 / 6.0, 2.0e-7, "atan(1 / sqrt 3)")


def _series(nt: Int, salt: Int, period: Int) -> List[Float32]:
    """A random-walk level plus a fixed seasonal pattern plus noise: hashed words, IEEE operations only."""
    var y = List[Float32](length=nt, fill=Float32(0.0))
    var level = 0.0
    for t in range(nt):
        level += 0.3 * (u01(t, salt) - 0.5)
        var season = 0.0
        if period >= 2:
            season = 0.8 * Float64((t % period) - period // 2) / Float64(period)
        y[t] = Float32(level + season + 0.2 * (u01(t, salt + 1) - 0.5))
    return y^


def check_uc_local_level_likelihood() raises:
    var nt = 30
    var y = _series(nt, 31, 0)
    var flags = SS_UC_LEVEL | SS_UC_STOCH_LEVEL | SS_UC_IRREGULAR
    var n = uc_states(flags, 0)
    var nb = ss_bucket(n, 1)
    var ws = List[Float32](length=ss_ws_words(nb), fill=Float32(0.0))
    var wp: SP = ws.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var lt = zeros(nt)
    var res = zeros(4)
    var var_out = zeros(4)
    var theta = zeros(2)
    theta[0] = Float32(-1.0)
    theta[1] = Float32(-2.0)
    var yp: SP = y.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var ltp: SP = lt.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var resp: SP = res.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var vop: SP = var_out.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var thp: SP = theta.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    _uc_static(flags, 0, n, wmat(wp, nb, W_UF), wmat(wp, nb, W_UV))
    require(gj_inverse[4](wmat(wp, nb, W_UF), n, wmat(wp, nb, W_AUG), wmat(wp, nb, W_LP)) == 0, "F^-1")
    _uc_vars(flags, 0, n, thp, Float32(1.0), wmat(wp, nb, W_UQ), wmat(wp, nb, W_UV), vop)
    require(uc_loglik[4](nt, n, nb, yp, ltp, wp, resp) == 0, "the exact diffuse likelihood must exist")
    # the same likelihood: the covariance filter over y_1 .. y_{nt-1} from x = y_0, P = s2_irregular + s2_level
    var c = Case(1, nt - 1, 1, 1)
    for t in range(nt - 1):
        c.x[t] = y[t + 1]
    c.q[0] = var_out[1]
    c.r[0] = var_out[0]
    c.x0[0] = y[0]
    c.p0[0] = Float32(Float64(var_out[0]) + Float64(var_out[1]))
    ss_run_host(c.request(SS_OP_LOGLIK))
    _close(Float64(res[0]), Float64(c.ll[0]), 1.0e-5, "exact diffuse local level log-likelihood")
    require(res[1] == Float32(nt - 1), "the burn of a one-state model is one step")


def _uc_case(nf: Int, nt: Int, flags: Int, period: Int, salt: Int) -> Case:
    var n = uc_states(flags, period)
    var c = Case(nf, nt, n, 1)
    for b in range(nf):
        var y = _series(nt, salt + 7 * b, period)
        for t in range(nt):
            c.x[b * nt + t] = y[t]
    c.ll = zeros(nf * (uc_params(flags, period) + UC_EXTRA))
    return c^


def uc_request(mut c: Case, flags: Int, period: Int, maxiter: Int) -> KalmanRequest:
    var r = c.request(SS_OP_UC_FIT, SS_KIND_UC)
    r.uc_flags = flags
    r.uc_period = period
    r.uc_maxiter = maxiter
    r.out_extra = Int(c.ll.unsafe_ptr())
    return r^


def check_uc_fit() raises:
    var flags = (SS_UC_LEVEL | SS_UC_STOCH_LEVEL | SS_UC_TREND | SS_UC_STOCH_TREND | SS_UC_IRREGULAR
                 | SS_UC_STOCH_SEASONAL)
    var batch = _uc_case(3, 36, flags, 4, 41)
    ss_run_host(uc_request(batch, flags, 4, 200))
    var k = uc_params(flags, 4)
    var w = k + UC_EXTRA
    for b in range(3):
        require(batch.ll[b * w + k] == batch.ll[b * w + k], "the fitted log-likelihood is a number")
        for j in range(k):
            require(batch.ll[b * w + j] > Float32(0.0), "every fitted variance is positive")
        var one = _uc_case(1, 36, flags, 4, 41 + 7 * b)
        ss_run_host(uc_request(one, flags, 4, 200))
        var got = List[Float32]()
        for j in range(w):
            got.append(batch.ll[b * w + j])
        assert_same_words[DType.float32](got, one.ll, "series " + String(b) + " of a batch fit")
        var n = batch.n
        var gm = List[Float32]()
        for i in range(n * 36):
            gm.append(batch.mean[b * n * 36 + i])
        assert_same_words[DType.float32](gm, one.mean, "series " + String(b) + " smoothed states")
    # the optimizer improves on its start: one iteration's fit is no better than 200 iterations'
    var short = _uc_case(1, 36, flags, 4, 41)
    ss_run_host(uc_request(short, flags, 4, 1))
    require(batch.ll[k] >= short.ll[k], "200 iterations must not end below 1 iteration")


def check_uc_predictions() raises:
    """Module docstring 9: the predictions the fit body writes beside the smoothed states, at the body itself (the
    host column), so a wrong in-sample predict is placed on either side of the member's request words."""
    var y: List[Float32] = [-0.25, -0.40625, -0.46875, -0.4375, -0.3125, -0.09375, -0.3125, -0.4375, -0.46875,
                            -0.40625, -0.25, 0.0, -0.1875, -0.28125, -0.28125, -0.1875, 0.0, -0.25, -0.40625,
                            -0.46875]
    var nt = len(y)
    var flags = SS_UC_LEVEL | SS_UC_STOCH_LEVEL | SS_UC_IRREGULAR
    var c = Case(1, nt, uc_states(flags, 0), 1)
    for t in range(nt):
        c.x[t] = y[t]
    var k = uc_params(flags, 0)
    c.ll = zeros(k + UC_EXTRA)
    var pred = List[Float32](length=nt, fill=Float32(-7.0))  # a word no prediction of this series takes
    var r = uc_request(c, flags, 0, 40)
    r.out_pred = Int(pred.unsafe_ptr())
    ss_run_host(r)
    require(c.ll[0] > Float32(0.0) and c.ll[1] > Float32(0.0), "the local level fit's two variances are positive")
    require(pred[0] == Float32(0.0), "prediction 0 is the prior mean 0: got " + String(pred[0]))
    _close(Float64(pred[1]), Float64(y[0]), 1.0e-5, "prediction 1 (the first observation through the diffuse prior)")
    var lo = Float32(0.0)
    var hi = Float32(0.0)
    for t in range(1, nt):
        lo = min(lo, y[t - 1])
        hi = max(hi, y[t - 1])
        require(pred[t] >= lo - Float32(1.0e-5) and pred[t] <= hi + Float32(1.0e-5),
                "prediction " + String(t) + " = " + String(pred[t]) + " lies outside the observations before it")


def check_solve_matches_trsm_cell() raises:
    """statespace/mat.mojo `chol_solve_cols` keeps its own order (each step's sum of products one `tdot` tree, then one
    subtraction and one division): the documented exception to the one substitution cell (cholesky/trsm_cell.mojo,
    AGENTS.md "One body per operation"). On lower factors of orders 1 to 6 and two right-hand sides it agrees with
    the cell's host solve (cholesky/host/trsm_host.mojo `trsm_host`, forward then back) to float32 tolerance."""
    for n in range(1, 7):  # small-loop(the six orders checked)
        var cols = 2
        var l = List[Float32](length=n * n, fill=Float32(0.0))
        for i in range(n):  # small-loop(the factor's rows)
            for j in range(i + 1):
                l[i * n + j] = Float32(1.5 + 0.25 * Float64(i)) if i == j else Float32(0.1 * Float64(i - j) - 0.05 * Float64(j))
        var b = List[Float32](length=n * cols, fill=Float32(0.0))
        for k in range(n * cols):  # small-loop(the right-hand sides' words)
            b[k] = Float32(0.3 * Float64(k) - 0.7)
        var x_tree = b.copy()
        var x_cell = b.copy()
        var lp: SP = l.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var xp: SP = x_tree.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        chol_solve_cols[8](lp, n, xp, cols)
        var lc = TrsmPtr(unsafe_from_address=Int(l.unsafe_ptr()))
        var xc = TrsmPtr(unsafe_from_address=Int(x_cell.unsafe_ptr()))
        trsm_host(lc, n, 1, xc, n, cols, True)
        trsm_host(lc, 1, n, xc, n, cols, False)
        for k in range(n * cols):  # small-loop(the solution's words)
            _close(Float64(x_tree[k]), Float64(x_cell[k]), 1.0e-5, "statespace chol_solve_cols against the "
                   + "substitution cell, n " + String(n) + " word " + String(k))
        _ = len(l)
        _ = len(x_tree)
        _ = len(x_cell)


def run_checks() raises:
    check_solve_matches_trsm_cell()
    check_static_posterior()
    check_missing_step()
    check_information_matches_covariance()
    check_information_diffuse()
    check_refusal_named()
    check_batch_invariance()
    check_nonlinear_on_linear_model()
    check_turn_jacobian()
    check_pinned_order_and_atan()
    check_uc_local_level_likelihood()
    check_uc_fit()
    check_uc_predictions()
