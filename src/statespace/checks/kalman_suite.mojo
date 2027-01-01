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
10. The intermediate results (task T10: statsmodels' forecasts_error, forecasts_error_cov, kalman_gain,
   predicted_state, predicted_state_cov, llf_obs) of a scalar random walk over three observations, the last missing,
   worked by hand; asking them changes no filtered word; the terms' tree sum is loglikelihood's word.
11. The same results of a batch of constant-velocity tracks against their definitions from the filter's own predicted
   states (v = z - H x_p, S = H P_p H' + R, G = F P_p H' S^{-1}); the extended and unscented filters, both forms, on
   that linear model agree with them (their gain is the filtered one: F times it is G).
12. The structural fit's results (and smoothed_state_disturbance) on check 9's local level series against the fit's
   own predictions, llf and smoothed level; the irregular-only model's closed forms.
13. A structural model of every component at once (level, trend, frequency seasonal, damped cycle, autoregression,
   regressors), two series: the terms' tree sum is llf, no smoothed variance is negative, and the level's smoothed
   disturbance is the smoothed level's step less the smoothed trend. The device suite runs the same case.
14. An autoregression alone starts from its stationary distribution: phi = (0.5, 0.25), s2 = 1 on 1, 2, 0. The
   autocovariances are 0.75 / (1.25 (0.75^2 - 0.5^2)) = 1.92 and 1.92 x 0.5 / 0.75 = 1.28; the innovations 1, 2 - 2 / 3
   and 0 - 1.25 have the variances 1.92, 1.92 - 1.28^2 / 1.92 = 16 / 15 and 1: llf = -4.9902475.
15. A fixed level, alone and with a fixed season of period 2, over 20,000 steps with s2 = 1: every step's smoothed state
   is the regression on all of them, whose variance is 1 / 20,000 (the level's and the season's columns are orthogonal)
   and whose level is the mean, 1. A difference of two covariances loses this at the first steps, where they are 20,000
   times it.
Serial by nature: each case is a few small filters; the host column splits a batch across the cores itself.
"""
from std.math import sqrt, log
from checks.numerics import identical_mul64
from checks.native_tests.testsuite_cases import require, assert_same_words
from statespace.arith import SP, tdot, tree_sum, s_atan2, s_atan, SS_PI
from statespace.request import (
    KalmanRequest, SS_OP_FILTER, SS_OP_SMOOTH, SS_OP_LOGLIK, SS_OP_INFO, SS_OP_UC_FIT, SS_KIND_LINEAR, SS_KIND_EKF,
    SS_KIND_UKF, SS_KIND_UC, SS_TM_CV, SS_TM_CT, SS_OM_POS, f32_bits, ss_ws_words, ss_bucket, UCS_K, UCS_N, UCS_KX,
    UCS_NQ,
)
from statespace.mat import chol_solve_cols
from cholesky.host.trsm_host import trsm_host, TrsmPtr
from statespace.structural import UC_EXTRA, uc_pair
from statespace.components import uc_run, uc_smooth
from statespace.uc_spec import UcParts, uc_spec_words, uc_centre_columns, uc_columns
from statespace.host import ss_run_host
from statespace.nonlinear import nl_f, nl_fjac
from statespace.checks.fixtures import (
    Case, static_scalar, tracking, u01, eye, zeros, uc_words, uc_states, uc_params, SS_UC_LEVEL, SS_UC_STOCH_LEVEL,
    SS_UC_IRREGULAR, SS_UC_TREND, SS_UC_STOCH_TREND, SS_UC_STOCH_SEASONAL,
)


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
    var det = identical_mul64(a, d) - identical_mul64(b, c)  # pinned (_common.md: x86-64 and Arm, one reference)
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
    _ = len(cf)  # lane w697: read through cfp in every step of the loop above (it was last named where cfp was taken)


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
    _ = len(a)  # lane w697: read through ap / vp above, each last named where its pointer was taken
    _ = len(v)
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
    var spec = uc_words(flags, 0)
    var var_out: List[Float32] = [0.375, 0.125]  # s2_irregular, s2_level
    var yp: SP = y.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var ltp: SP = lt.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var vop: SP = var_out.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var sp: SP = spec.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    require(uc_run[4, False](sp, nt, yp, yp, vop, True, ltp, wp, ltp, ltp, ltp, ltp) == 0,
            "the exact diffuse likelihood must exist")
    require(lt[0] == Float32(0.0), "the burn of a one-state model is one step")
    var llf = tree_sum(ltp, nt)
    # lane w697: read through the pointers above, each last named where its pointer was taken
    _ = len(ws)
    _ = len(lt)
    _ = len(spec)
    # the same likelihood: the covariance filter over y_1 .. y_{nt-1} from x = y_0, P = s2_irregular + s2_level
    var c = Case(1, nt - 1, 1, 1)
    for t in range(nt - 1):
        c.x[t] = y[t + 1]
    c.q[0] = var_out[1]
    c.r[0] = var_out[0]
    c.x0[0] = y[0]
    c.p0[0] = Float32(Float64(var_out[0]) + Float64(var_out[1]))
    ss_run_host(c.request(SS_OP_LOGLIK))
    _close(Float64(llf), Float64(c.ll[0]), 1.0e-5, "exact diffuse local level log-likelihood")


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
    c.spec = uc_words(flags, period)
    return _uc_request_of(c, maxiter)


def _uc_request_of(mut c: Case, maxiter: Int) -> KalmanRequest:
    """The fit request of the case's own words (`Case.spec`) and regressors."""
    var r = c.request(SS_OP_UC_FIT, SS_KIND_UC)
    r.nb = ss_bucket(c.n, Int(c.spec[UCS_KX]))
    r.uc_spec = Int(c.spec.unsafe_ptr())
    r.uc_spec_count = len(c.spec)
    if len(c.xreg) > 0:
        r.uc_x = Int(c.xreg.unsafe_ptr())
        r.uc_rows = c.nt
    r.uc_maxiter = maxiter
    r.out_extra = Int(c.ll.unsafe_ptr())
    return r^


def uc_whole_case() -> Case:
    """Two series of a model of every component: a level, a trend, a frequency seasonal of period 3, a damped cycle, an
    autoregression of order 2, two regressors (one with a mean of 100), an irregular part: eight states, nine searched
    parameters."""
    var parts = UcParts()
    parts.irregular = True
    parts.level = True
    parts.stochastic_level = True
    parts.trend = True
    parts.freq_periods.append(3.0)
    parts.freq_harmonics.append(1)
    parts.freq_stochastic.append(True)
    parts.cycle = True
    parts.stochastic_cycle = True
    parts.damped_cycle = True
    parts.ar = 2
    parts.regressors = 2
    var laid = uc_spec_words(parts)
    var w = laid[0].copy()
    var nf = 2
    var nt = 40
    var c = Case(nf, nt, Int(w[UCS_N]), 1)
    var raw = List[Float32]()
    for b in range(nf):
        var y = _series(nt, 71 + 7 * b, 3)
        for t in range(nt):
            var x0 = Float32(u01(t, 91 + b) - 0.5)
            var x1 = Float32(100.0 + u01(t, 95 + b))
            raw.append(x0)
            raw.append(x1)
            c.x[b * nt + t] = y[t] + Float32(2.0) * x0 - Float32(0.5) * x1
    uc_centre_columns(w, raw, nf * nt, True)
    c.xreg = uc_columns(w, raw, nf * nt)
    c.spec = w^
    c.ll = zeros(nf * (len(laid[1]) + UC_EXTRA))
    return c^


def uc_whole_request(mut c: Case) -> KalmanRequest:
    """`uc_whole_case`'s fit, a few iterations, with every intermediate result."""
    var r = _uc_request_of(c, 6)
    c.ask_extras(r, Int(c.spec[UCS_NQ]))
    return r^


def check_uc_whole() raises:
    """Module docstring 13."""
    var c = uc_whole_case()
    ss_run_host(uc_whole_request(c))
    var nt = c.nt
    var n = c.n
    var k = Int(c.spec[UCS_K])
    var w = k + 2 + UC_EXTRA
    for b in range(c.nf):
        require(_tree_sum_of(_slice(c.x_llt, b * nt, nt)) == c.ll[b * w + k + 2], "the terms' tree sum is the fitted llf word")
        for i in range(n):
            for t in range(nt):
                require(c.cov[b * n * n * nt + (i * n + i) * nt + t] >= Float32(0.0), "a smoothed variance is not negative")
        # the level's smoothed disturbance is the level's step less the trend's (state 1), 0 at the last step
        for t in range(nt - 1):
            var level = b * n * nt
            var step = Float64(c.mean[level + t + 1]) - Float64(c.mean[level + t]) - Float64(c.mean[level + nt + t])
            _close(Float64(c.x_sdist[b * Int(c.spec[UCS_NQ]) * nt + t]), step, 2.0e-3, "smoothed level disturbance " + String(t))


def check_uc_autoregression_start() raises:
    """Module docstring 14."""
    var parts = UcParts()
    parts.ar = 2
    var laid = uc_spec_words(parts)
    var spec = laid[0].copy()
    var y: List[Float32] = [1.0, 2.0, 0.0]
    var par: List[Float32] = [1.0, 0.5, 0.25]  # sigma2.ar, ar.L1, ar.L2
    var ws = List[Float32](length=ss_ws_words(4), fill=Float32(0.0))
    var lt = zeros(3)
    var sp: SP = spec.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var yp: SP = y.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var pp: SP = par.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var wp: SP = ws.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var ltp: SP = lt.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    require(uc_run[4, False](sp, 3, yp, yp, pp, True, ltp, wp, ltp, ltp, ltp, ltp) == 0,
            "a stationary autoregression has a likelihood")
    _close(Float64(tree_sum(ltp, 3)), -4.9902475, 1.0e-5, "the stationary autoregression's log-likelihood")
    # read through the pointers above, each named past that use
    _ = len(spec)
    _ = len(y)
    _ = len(par)
    _ = len(ws)
    _ = len(lt)


def check_uc_long_series() raises:
    """Module docstring 15."""
    var nt = 20000
    for form in range(2):  # a fixed level; a fixed level with a fixed season of period 2
        var flags = SS_UC_LEVEL | SS_UC_IRREGULAR
        var period = 2 * form
        var spec = uc_words(flags, period)
        var n = uc_states(flags, period)
        var par: List[Float32] = [1.0]  # sigma2.irregular
        var y = List[Float32](length=nt, fill=Float32(0.0))
        for t in range(nt):  # the pairs 0, 0 and 2, 2 in turn: the mean is 1 and the season's part 0
            y[t] = Float32(2.0) if (t // 2) % 2 == 1 else Float32(0.0)
        var ws = List[Float32](length=ss_ws_words(4), fill=Float32(0.0))
        var lt = zeros(nt)
        var pm = zeros(nt * n)
        var pc = zeros(nt * n * n)
        var sm = zeros(nt * n)
        var sc = zeros(nt * n * n)
        var sp: SP = spec.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var pp: SP = par.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var yp: SP = y.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var wp: SP = ws.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var ltp: SP = lt.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var pmp: SP = pm.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var pcp: SP = pc.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var smp: SP = sm.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var scp: SP = sc.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        require(uc_run[4, True](sp, nt, yp, yp, pp, True, ltp, wp, pmp, pcp, scp, smp) == 0, "a fixed level has a likelihood")
        uc_smooth[4](sp, nt, yp, yp, Float32(1.0), wp, pmp, pcp, smp, scp, ltp, 0)
        for t in range(nt):
            for i in range(n):
                _close(Float64(sc[(t * n + i) * n + i]) * Float64(nt), 1.0, 3.0e-3, "a fixed state's smoothed variance, step "
                       + String(t))
            _close(Float64(sm[t * n]), 1.0, 1.0e-3, "a fixed level's smoothed mean, step " + String(t))
        # read through the pointers above, each named past that use
        _ = len(spec)
        _ = len(par)
        _ = len(y)
        _ = len(ws)
        _ = len(lt)
        _ = len(pm)
        _ = len(pc)
        _ = len(sm)
        _ = len(sc)


def _slice(words: List[Float32], first: Int, count: Int) -> List[Float32]:
    var got = List[Float32](capacity=count)
    for i in range(count):
        got.append(words[first + i])
    return got^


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


def check_uc_pair_not_taken() raises:
    """The structural fit's L-BFGS with a full memory: the slot the next pair goes to holds the oldest pair (s = u = 3).
    A step of 1 whose gradient falls by 1 has s'u = -1 and must leave that pair as it stands; one whose gradient rises
    by 2 has s'u = 2 and takes the slot."""
    var w: List[Float32] = [3.0, 3.0, 1.0, 0.0, -1.0, 0.0]  # s, u, th, to, g, go
    var p = SP(unsafe_from_address=Int(w.unsafe_ptr()))
    var sy = uc_pair(p.unsafe_offset(2), p.unsafe_offset(3), p.unsafe_offset(4), p.unsafe_offset(5), p, p.unsafe_offset(1), 1)
    require(sy == Float32(-1.0), "the refused pair's s'u")
    require(w[0] == Float32(3.0) and w[1] == Float32(3.0), "a pair not taken was written over the oldest pair")
    w[4] = Float32(2.0)
    sy = uc_pair(p.unsafe_offset(2), p.unsafe_offset(3), p.unsafe_offset(4), p.unsafe_offset(5), p, p.unsafe_offset(1), 1)
    require(sy == Float32(2.0) and w[0] == Float32(1.0) and w[1] == Float32(2.0), "the taken pair's words")
    _ = len(w)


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


def _tree_sum_of(words: List[Float32]) -> Float32:
    """The pinned tree sum of `words` (statespace/arith.mojo `tree_sum`), over a copy (the sum is in place)."""
    var cp = words.copy()
    var p: SP = cp.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var s = tree_sum(p, len(cp))
    _ = len(cp)  # read through p above
    return s


def check_intermediates_scalar() raises:
    """Module docstring 10: a scalar random walk (F = H = Q = R = P0 = 1, x0 = 0) over z = 1, 2, NaN, worked by hand.
    Step 0: x_p 0, P_p 1, v 1, S 2, K 1/2, x_f 1/2, P_f 1/2. Step 1: x_p 1/2, P_p 3/2, v 3/2, S 5/2, K 3/5, x_f 7/5,
    P_f 3/5. Step 2 (missing): x_p 7/5, P_p 8/5, no update: v NaN, S = P_p + R = 13/5 (statsmodels' fill), gain 0, term
    0. Past the data: x_p 7/5, P_p 13/5. statsmodels' gain is F K = K here. The terms are -1/2 (log 2 pi + log S +
    v^2 / S). Asking changes no filtered word, and the terms' tree sum is loglikelihood's word."""
    var c = Case(1, 3, 1, 1)
    c.x[0] = Float32(1.0)
    c.x[1] = Float32(2.0)
    c.x[2] = Float32(0.0) / Float32(0.0)
    var r = c.request(SS_OP_FILTER)
    c.ask_extras(r, 0)
    ss_run_host(r)
    _close(Float64(c.x_innov[0]), 1.0, 1.0e-6, "innovation 0")
    _close(Float64(c.x_innov[1]), 1.5, 1.0e-6, "innovation 1")
    require(c.x_innov[2] != c.x_innov[2], "the missing step's innovation is NaN: got " + String(c.x_innov[2]))
    var s_want: List[Float64] = [2.0, 2.5, 2.6]
    var k_want: List[Float64] = [0.5, 0.6, 0.0]
    var two_pi = 2.0 * 3.141592653589793
    var l_want: List[Float64] = [-0.5 * (log(two_pi) + log(2.0) + 0.5), -0.5 * (log(two_pi) + log(2.5) + 0.9), 0.0]
    for t in range(3):
        _close(Float64(c.x_scov[t]), s_want[t], 2.0e-6, "innovation variance " + String(t))
        _close(Float64(c.x_gain[t]), k_want[t], 2.0e-6, "gain " + String(t))
        _close(Float64(c.x_llt[t]), l_want[t], 2.0e-6, "log-likelihood term " + String(t))
    require(c.x_gain[2] == Float32(0.0) and c.x_llt[2] == Float32(0.0), "a missing step's gain and term are 0")
    var pm_want: List[Float64] = [0.0, 0.5, 1.4, 1.4]
    var pc_want: List[Float64] = [1.0, 1.5, 1.6, 2.6]
    for t in range(4):
        _close(Float64(c.x_pmean[t]), pm_want[t], 2.0e-6, "predicted mean " + String(t))
        _close(Float64(c.x_pcov[t]), pc_want[t], 2.0e-6, "predicted variance " + String(t))
    var plain = Case(1, 3, 1, 1)
    plain.x[0] = Float32(1.0)
    plain.x[1] = Float32(2.0)
    plain.x[2] = Float32(0.0) / Float32(0.0)
    ss_run_host(plain.request(SS_OP_FILTER))
    assert_same_words[DType.float32](c.mean, plain.mean, "asking the intermediate results: filtered means")
    assert_same_words[DType.float32](c.cov, plain.cov, "asking the intermediate results: filtered covariances")
    ss_run_host(plain.request(SS_OP_LOGLIK))
    require(_tree_sum_of(c.x_llt) == plain.ll[0], "the terms' tree sum is loglikelihood's word")


def check_intermediates_tracking() raises:
    """Module docstring 11: a batch of two constant-velocity tracks. The linear filter's results with every one asked:
    its filtered words unchanged; v = z - H x_p (x_p its predicted mean), S = H P_p H' + R and statsmodels' gain
    G = F P_p H' S^{-1} from its own predicted covariance, to float32 tolerance; the terms sum to loglikelihood's word.
    The extended and unscented filters (both forms) on the same linear model: the same predicted states, innovations
    and their covariances to 2e-4, and F times their filtered gain equal to the linear G."""
    var lin = tracking(2, 10, Float32(0.5))
    var r = lin.request(SS_OP_FILTER)
    lin.ask_extras(r, 0)
    ss_run_host(r)
    var plain = tracking(2, 10, Float32(0.5))
    ss_run_host(plain.request(SS_OP_FILTER))
    assert_same_words[DType.float32](lin.mean, plain.mean, "tracking with the results asked: filtered means")
    assert_same_words[DType.float32](lin.cov, plain.cov, "tracking with the results asked: filtered covariances")
    var n = 4
    var m = 2
    var nt = 10
    for b in range(2):
        for t in range(nt):
            var pm = (b * (nt + 1) + t) * n
            var pc = (b * (nt + 1) + t) * n * n
            for k in range(m):
                var hx = 0.0
                for j in range(n):
                    hx += identical_mul64(Float64(lin.h[k * n + j]), Float64(lin.x_pmean[pm + j]))
                _close(Float64(lin.x_innov[(b * nt + t) * m + k]), Float64(lin.x[(b * nt + t) * m + k]) - hx, 1.0e-5,
                       "innovation (" + String(b) + ", " + String(t) + ", " + String(k) + ")")
            # S = H P_p H' + R; G = F P_p H' S^{-1} (2 x 2 inverse in float64)
            var hp = List[Float64](length=m * n, fill=0.0)
            for k in range(m):
                for j in range(n):
                    for l in range(n):
                        hp[k * n + j] += identical_mul64(Float64(lin.h[k * n + l]), Float64(lin.x_pcov[pc + l * n + j]))
            var s = List[Float64](length=m * m, fill=0.0)
            for k in range(m):
                for l in range(m):
                    var acc = Float64(lin.r[k * m + l])
                    for j in range(n):
                        acc += identical_mul64(hp[k * n + j], Float64(lin.h[l * n + j]))
                    s[k * m + l] = acc
                    _close(Float64(lin.x_scov[((b * nt + t) * m + k) * m + l]), acc, 1.0e-4,
                           "innovation covariance (" + String(b) + ", " + String(t) + ")")
            var inv = _inv2(s[0], s[1], s[2], s[3])
            var si: List[Float64] = [inv[0], inv[1], inv[2], inv[3]]
            for i in range(n):
                for k in range(m):
                    var g = 0.0
                    for j in range(n):
                        for l in range(m):
                            var fh = identical_mul64(Float64(lin.f[i * n + j]), hp[l * n + j])
                            g += identical_mul64(fh, si[l * m + k])
                    _close(Float64(lin.x_gain[((b * nt + t) * n + i) * m + k]), g, 1.0e-4,
                           "gain (" + String(b) + ", " + String(t) + ", " + String(i) + ", " + String(k) + ")")
    var ll = tracking(2, 10, Float32(0.5))
    ss_run_host(ll.request(SS_OP_LOGLIK))
    for b in range(2):
        var row = List[Float32]()
        for t in range(nt):
            row.append(lin.x_llt[b * nt + t])
        require(_tree_sum_of(row) == ll.ll[b], "track " + String(b) + ": the terms' tree sum is loglikelihood's word")
    for which in range(3):
        var other = tracking(2, 10, Float32(0.5))
        var kind = SS_KIND_EKF if which == 0 else SS_KIND_UKF
        var sq = 0 if which == 1 else 1
        var ro = _nl_request(other, SS_OP_FILTER, kind, sq, Float32(0.5))
        other.ask_extras(ro, 0)
        ss_run_host(ro)
        var form = "nonlinear form " + String(which)
        for i in range(len(lin.x_pmean)):
            _close(Float64(other.x_pmean[i]), Float64(lin.x_pmean[i]), 2.0e-4, form + " predicted mean " + String(i))
        for i in range(len(lin.x_pcov)):
            require(abs(Float64(other.x_pcov[i]) - Float64(lin.x_pcov[i])) <= 2.0e-4 * max(1.0, abs(Float64(
                lin.x_pcov[i]))), form + " predicted covariance word " + String(i))
        for i in range(len(lin.x_innov)):
            _close(Float64(other.x_innov[i]), Float64(lin.x_innov[i]), 2.0e-4, form + " innovation " + String(i))
        for i in range(len(lin.x_scov)):
            _close(Float64(other.x_scov[i]), Float64(lin.x_scov[i]), 2.0e-4, form + " innovation covariance " + String(i))
        for i in range(len(lin.x_llt)):
            _close(Float64(other.x_llt[i]), Float64(lin.x_llt[i]), 2.0e-4, form + " log-likelihood term " + String(i))
        for b in range(2):
            for t in range(nt):
                for i in range(n):
                    for k in range(m):
                        var g = 0.0
                        for j in range(n):
                            var kg = Float64(other.x_gain[((b * nt + t) * n + j) * m + k])
                            g += identical_mul64(Float64(lin.f[i * n + j]), kg)
                        _close(g, Float64(lin.x_gain[((b * nt + t) * n + i) * m + k]), 2.0e-4,
                               form + " F times the filtered gain (" + String(t) + ", " + String(i) + ")")


def check_uc_intermediates() raises:
    """Module docstring 12: the structural fit's results, asked at the body (the host column), on the local level series
    of check 9: the terms' tree sum is the fitted llf word; each innovation is the observation minus the in-sample
    prediction the fit writes (the same words: the filter's own form of it); with Z = 1 and T = 1 the predicted state
    is that prediction, the innovation variance is P_p + s2_irregular and statsmodels' gain is P_p / S; the smoothed
    level disturbance is the smoothed level's step, 0 at the last step; the prediction past the data is the last
    smoothed (filtered) level. The irregular-only model's results are closed: the observation, s2_irregular, 0."""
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
    var pred = List[Float32](length=nt, fill=Float32(-7.0))
    var r = uc_request(c, flags, 0, 40)
    r.out_pred = Int(pred.unsafe_ptr())
    c.ask_extras(r, 1)
    ss_run_host(r)
    require(_tree_sum_of(c.x_llt) == c.ll[k], "the terms' tree sum is the fitted llf word")
    var s2 = Float64(c.ll[0])  # sigma2.irregular
    for t in range(nt):
        _close(Float64(c.x_innov[t]), Float64(y[t]) - Float64(pred[t]), 1.0e-6, "innovation " + String(t))
        _close(Float64(c.x_pmean[t]), Float64(pred[t]), 1.0e-6, "predicted level " + String(t))
        _close(Float64(c.x_scov[t]), Float64(c.x_pcov[t]) + s2, 1.0e-5, "innovation variance " + String(t))
        _close(Float64(c.x_gain[t]), Float64(c.x_pcov[t]) / Float64(c.x_scov[t]), 1.0e-5, "gain " + String(t))
    for t in range(nt - 1):
        _close(Float64(c.x_sdist[t]), Float64(c.mean[t + 1]) - Float64(c.mean[t]), 1.0e-5,
               "smoothed level disturbance " + String(t))
    require(c.x_sdist[nt - 1] == Float32(0.0), "the last smoothed disturbance is 0")
    _close(Float64(c.x_pmean[nt]), Float64(c.mean[nt - 1]), 1.0e-6, "the prediction past the data")
    # the irregular-only model (statsmodels' default UnobservedComponents)
    var irr = SS_UC_IRREGULAR
    var d = Case(1, nt, uc_states(irr, 0), 1)
    for t in range(nt):
        d.x[t] = y[t]
    d.ll = zeros(uc_params(irr, 0) + UC_EXTRA)
    var ri = uc_request(d, irr, 0, 40)
    d.ask_extras(ri, 0)
    ss_run_host(ri)
    for t in range(nt):
        require(d.x_innov[t] == y[t] and d.x_scov[t] == d.ll[0] and d.x_gain[t] == Float32(0.0),
                "the irregular-only model's step " + String(t) + ": the observation, s2_irregular and 0")
    for t in range(nt + 1):
        require(d.x_pmean[t] == Float32(0.0) and d.x_pcov[t] == Float32(0.0), "its known zero state")
    require(_tree_sum_of(d.x_llt) == d.ll[1], "the irregular-only terms' tree sum is its llf word")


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
    check_uc_pair_not_taken()
    check_uc_fit()
    check_uc_predictions()
    check_intermediates_scalar()
    check_intermediates_tracking()
    check_uc_intermediates()
    check_uc_whole()
    check_uc_autoregression_start()
    check_uc_long_series()
