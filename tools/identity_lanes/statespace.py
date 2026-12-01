# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# THE STATE-SPACE FAMILY'S LANES (release family `statespace`; lane nf-kalman, 2026-12-01).
#
# tools/identity_break.py executes this file in its own namespace after `functions*.py` (fragments load in sorted
# order), so the `_functions_*` helpers defined there exist. Every lane here loads the state-space bindings
# (`_mojolearn_x_statespace_host`, and `_mojolearn_x_statespace` on a GPU) and nothing of another family, so a
# state-space change re-records only these lanes. Every method has a GPU route (one thread per filter, the same
# bodies as the host column): both sides are recorded and the GPU column must equal the CPU column word for word.
#
# LIGHT, DEDICATED FIXTURES (AGENTS.md "Verification has light fixtures"): a few filters of at most 12 steps, each
# code path reached once: the three dimension buckets (4: a 2-D constant-velocity track; 8: a 2-D constant-
# acceleration track; 16: a 3-D constant-acceleration track), shared and per-filter model arrays, one missing step,
# the information filter with a diffuse prior; the extended and unscented filters in the covariance and square-root
# forms on the constant-turn model with range-bearing observations (and the constant-velocity / position model); the
# structural fit of a small batch (local linear trend with a seasonal of period 4) and of one local level series, at
# 40 Nelder-Mead iterations at most (the optimizer's loop is the point, not its convergence).
# Inputs are hashed-stream words and IEEE adds and multiplies only (no platform transcendental), so every box gets
# the same input words.


def _ss_cv(nf, nt, dt, tag):
    """nf 2-D constant-velocity tracks of nt steps observed in position (X: (nf, nt, 2)) and the model."""
    t = np.arange(nt, dtype=np.float32)[None, :]
    v = _hw((nf, 2), tag + ":v", -1.5, 1.5)
    X = np.empty((nf, nt, 2), dtype=np.float32)
    for k in range(2):  # glue: the two position components of the fixture
        X[:, :, k] = (v[:, k:k + 1] * (t * np.float32(dt))) + _hw((nf, nt), tag + ":e%d" % k, -0.3, 0.3)
    F = np.eye(4, dtype=np.float32)
    F[0, 2] = F[1, 3] = dt
    H = np.zeros((2, 4), dtype=np.float32)
    H[0, 0] = H[1, 1] = 1.0
    Q = np.diag(np.array([0.01, 0.01, 0.05, 0.05], dtype=np.float32))
    R = np.diag(np.array([0.09, 0.09], dtype=np.float32))
    return np.ascontiguousarray(X), F, H, Q, R


def _ss_ca(dims, nt, tag):
    """One constant-acceleration track in `dims` dimensions (state 3 * dims: positions, velocities, accelerations),
    observed in position (X: (nt, dims)), and the model."""
    n = 3 * dims
    F = np.eye(n, dtype=np.float32)
    for d in range(dims):  # glue: the model's dimensions
        F[d, dims + d] = 1.0
        F[d, 2 * dims + d] = 0.5
        F[dims + d, 2 * dims + d] = 1.0
    H = np.zeros((dims, n), dtype=np.float32)
    for d in range(dims):  # glue: the model's dimensions
        H[d, d] = 1.0
    t = np.arange(nt, dtype=np.float32)[:, None]
    a = _hw((1, dims), tag + ":a", -0.2, 0.2)
    X = (np.float32(0.5) * a) * (t * t) + _hw((nt, dims), tag + ":e", -0.2, 0.2)
    Q = np.float32(0.01) * np.eye(n, dtype=np.float32)
    R = np.float32(0.04) * np.eye(dims, dtype=np.float32)
    return np.ascontiguousarray(X.astype(np.float32)), F, H, Q, R


@lane("fn-statespace-kf")
def _(ml, X, yc, yr, Xh=None):
    """mojolearn.statespace.KalmanFilter (lane nf-kalman, 2026-12-01; RECORD OWED): three 12-step constant-velocity
    tracks (bucket 4) with one missing step, filtered, smoothed and scored as one batch; the same batch with
    per-filter observation covariances; one track alone; the information filter with a diffuse prior; a 2-D and a
    3-D constant-acceleration track (buckets 8 and 16), smoothed and scored."""
    Xb, F, H, Q, R = _ss_cv(3, 12, 0.5, "fn-statespace-kf")
    Xb[1, 5, 0] = np.nan  # one missing step
    Rb = np.ascontiguousarray(np.stack([R, np.float32(2.0) * R, np.float32(0.5) * R]))
    X8, F8, H8, Q8, R8 = _ss_ca(2, 10, "fn-statespace-kf:ca2")
    X16, F16, H16, Q16, R16 = _ss_ca(3, 8, "fn-statespace-kf:ca3")
    S = ml.statespace

    def kf(f, h, q, r, n):
        return S.KalmanFilter(transition_matrices=f, observation_matrices=h, transition_covariance=q,
                              observation_covariance=r,
                              initial_state_covariance=np.float32(4.0) * np.eye(n, dtype=np.float32))

    return _functions_resident(ml, "statespace.KalmanFilter", lambda p: dict(
        filt=_functions_d(kf(F, H, Q, R, 4).filter(p(Xb))),
        smooth=_functions_d(kf(F, H, Q, R, 4).smooth(p(Xb))),
        ll=_functions_d(kf(F, H, Q, R, 4).loglikelihood(p(Xb))),
        per=_functions_d(kf(F, H, Q, Rb, 4).smooth(p(Xb))),
        one=_functions_d(kf(F, H, Q, R, 4).filter(p(Xb[0])), kf(F, H, Q, R, 4).loglikelihood(p(Xb[0]))),
        info=_functions_d(kf(F, H, Q, R, 4).filter_information(p(Xb), np.zeros(4, dtype=np.float32),
                                                                np.zeros((4, 4), dtype=np.float32))),
        b8=_functions_d(kf(F8, H8, Q8, R8, 6).smooth(p(X8)), kf(F8, H8, Q8, R8, 6).loglikelihood(p(X8))),
        b16=_functions_d(kf(F16, H16, Q16, R16, 9).smooth(p(X16)), kf(F16, H16, Q16, R16, 9).loglikelihood(p(X16)))),
        form="scalar")


def _ss_rb(nf, nt, tag):
    """nf range-bearing tracks (X: (nf, nt, 2)): ranges about 20 growing, bearings about 0.1 turning; hashed-stream
    words and IEEE adds and multiplies only."""
    t = np.arange(nt, dtype=np.float32)[None, :]
    X = np.empty((nf, nt, 2), dtype=np.float32)
    X[:, :, 0] = np.float32(20.0) + np.float32(0.4) * t + _hw((nf, nt), tag + ":r", -0.2, 0.2)
    X[:, :, 1] = np.float32(0.1) + np.float32(0.02) * t + _hw((nf, nt), tag + ":b", -0.01, 0.01)
    return np.ascontiguousarray(X)


@lane("fn-statespace-nl")
def _(ml, X, yc, yr, Xh=None):
    """mojolearn.statespace.ExtendedKalmanFilter and UnscentedKalmanFilter (lane nf-kalman, 2026-12-01; RECORD
    OWED): three 10-step range-bearing tracks on the constant-turn model, each filter in the covariance and the
    square-root form, filtered and scored; the constant-velocity / position model once for each filter."""
    Xr = _ss_rb(3, 10, "fn-statespace-nl")
    Xp, _F, _H, _Q, _R = _ss_cv(3, 10, 0.5, "fn-statespace-nl:cv")
    S = ml.statespace
    x0 = np.array([20.0, 2.0, 0.4, 0.8, 0.0], dtype=np.float32)
    P0 = np.diag(np.array([1.0, 1.0, 0.25, 0.25, 0.01], dtype=np.float32))
    Q = np.diag(np.array([0.01, 0.01, 0.02, 0.02, 0.001], dtype=np.float32))
    R = np.diag(np.array([0.04, 0.0004], dtype=np.float32))

    def turn(cls, sq):
        return cls(transition_model="constant_turn", observation_model="range_bearing", dt=0.5,
                   sensor_position=(-1.0, 0.0), transition_covariance=Q, observation_covariance=R,
                   initial_state_mean=x0, initial_state_covariance=P0, square_root=sq)

    def parts(f, Xs):
        return _functions_d(f.filter(Xs), f.loglikelihood(Xs))

    return _functions_resident(ml, "statespace.UnscentedKalmanFilter", lambda p: dict(
        ekf=parts(turn(S.ExtendedKalmanFilter, False), p(Xr)),
        ekf_sqrt=parts(turn(S.ExtendedKalmanFilter, True), p(Xr)),
        ukf=parts(turn(S.UnscentedKalmanFilter, False), p(Xr)),
        ukf_sqrt=parts(turn(S.UnscentedKalmanFilter, True), p(Xr)),
        ekf_cv=parts(S.ExtendedKalmanFilter(dt=0.5), p(Xp)),
        ukf_cv=parts(S.UnscentedKalmanFilter(dt=0.5, square_root=True), p(Xp))), form="scalar")


def _ss_series(ns, nt, period, tag):
    """ns series of nt steps: a cumulative hashed walk plus a fixed seasonal pattern plus hashed noise (IEEE adds and
    multiplies only; np.cumsum adds in index order)."""
    walk = np.cumsum(_hw((ns, nt), tag + ":w", -0.15, 0.15), axis=1, dtype=np.float32)
    season = np.zeros(nt, dtype=np.float32)
    if period:
        season = (np.arange(nt) % period - period // 2).astype(np.float32) * np.float32(0.2)
    return np.ascontiguousarray((walk + season[None, :] + _hw((ns, nt), tag + ":e", -0.1, 0.1)).astype(np.float32))


@lane("fn-statespace-uc")
def _(ml, X, yc, yr, Xh=None):
    """mojolearn.statespace.UnobservedComponents (lane nf-kalman, 2026-12-01; RECORD OWED): three 24-step series
    fitted as one batch (local linear trend, stochastic seasonal of period 4) and one local level series with a
    missing step, each at maxiter=40; each part digests the variances, llf, aic, bic, the burn-adjusted count, the
    optimizer's counters and the smoothed states and covariances."""
    Yb = _ss_series(3, 24, 4, "fn-statespace-uc")
    y1 = _ss_series(1, 20, 0, "fn-statespace-uc:ll")[0].copy()
    y1[7] = np.nan
    S = ml.statespace

    def parts(res):
        # lane cov-nf-a (2026-12-01): and the results' digest_ and training_digest_ (hashed natively), each read
        # twice: a second read that differs fails the cell
        digests = []
        for name in ("digest_", "training_digest_"):  # glue: the two digest reads of one results object
            first, again = getattr(res, name), getattr(res, name)
            if first != again:
                raise RuntimeError(f"UnobservedComponentsResults.{name} moved between two reads: {first} -> {again}")
            digests.append(np.frombuffer(first.encode("ascii"), dtype=np.uint8))
        return _functions_d(res.params, res.llf, res.aic, res.bic, res.nobs_effective, res.mle_retvals,
                            res.smoothed_state, res.smoothed_state_cov, digests)

    return _functions_resident(ml, "statespace.UnobservedComponents", lambda p: dict(
        batch=parts(S.UnobservedComponents(p(Yb), level="lltrend", seasonal=4).fit(maxiter=40)),
        level=parts(S.UnobservedComponents(p(y1), level="local level").fit(maxiter=40))), form="scalar")


_batch_decl(_FUNCTIONS_BATCH_NA, "fn-statespace-kf", "fn-statespace-nl", "fn-statespace-uc")
