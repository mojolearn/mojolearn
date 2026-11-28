# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# THE LINEAR LANE'S IDENTITY LANES.
#
# Owned by the `linear` expansion lane. tools/identity_break.py executes this
# file in ITS OWN namespace after every helper and registry exists
# (`_load_lane_fragments`), so a lane here is written exactly like a lane there:
#
#     @lane("linear-example")
#     def _(ml, X, yc, yr, Xh=None):
#         m = ml.Example().fit(X)
#         return _fit(dict(out=_h(m.transform(X[:256]))), m, lambda e: (e.transform(Xh[:256]),))
#
#     _batch_decl(_rows_calls("transform", sl=slice(0, 256)), "linear-example")
#
# Rules the loader enforces: spell every lane name literally; add only your
# own lanes (to LANES and the per-lane registries); rebind no existing name;
# prefix your own helpers with `_linear_`. No imports are needed: np, _h,
# _fit, _rows_calls and the rest are this module's.


def _linear_reg_fit(m, X, yr, Xh):
    return _fit(dict(coef=_h(m.coef_), intercept=_h(m.intercept_), predict=_h(m.predict(X[:256]))),
                m, lambda e: (e.predict(Xh[:256]),))


def _linear_clf_fit(m, X, yc, Xh):
    return _fit(dict(coef=_h(m.coef_), intercept=_h(m.intercept_), decision=_h(m.decision_function(X[:256]))),
                m, lambda e: (e.decision_function(Xh[:256]), e.predict(Xh[:256])))


@lane("x-sgd-clf")
def _(ml, X, yc, yr, Xh=None):
    m = ml.SGDClassifier(loss="log_loss", penalty="elasticnet", max_iter=5, tol=None, random_state=3).fit(X[:2000], yc[:2000])
    return _linear_clf_fit(m, X, yc, Xh)


@lane("x-sgd-reg")
def _(ml, X, yc, yr, Xh=None):
    m = ml.SGDRegressor(loss="huber", penalty="l1", max_iter=5, tol=None, random_state=3).fit(X[:2000], yr[:2000])
    return _linear_reg_fit(m, X, yr, Xh)


_batch_decl(_rows_calls("predict", sl=slice(0, 256)), "x-sgd-reg")
_batch_decl(_rows_calls("decision_function", sl=slice(0, 256)), "x-sgd-clf")


def _linear_pos_target(X, yr):
    """A positive count-like target from the fixture's regression target:
    exp of a scaled copy, so the GLM lanes see y > 0 on every fixture."""
    z = (yr - yr.mean()) / (yr.std() + np.float32(1e-6))
    # NumPy dispatches exp to different Arm/x86 SIMD approximations: the
    # same 2,000 float32 arguments differed in 791 target words on M4/EPYC.
    # Use decimal's software exp at 40 digits (the same digits on every host,
    # no libm), rounded to binary64 and then to f32. Before 2026-11-15 this
    # was the product's `_portable_math.exp` polynomial; both are within a
    # binary64 ulp of e^x, far inside one f32 rounding step on [-2, 2].
    import decimal
    ctx = decimal.Context(prec=40, rounding=decimal.ROUND_HALF_EVEN)
    arg = np.clip(z, -4, 4) * np.float32(0.5)
    return np.asarray([float(ctx.exp(decimal.Decimal(float(v)))) for v in arg], dtype=np.float32)


@lane("x-glm-poisson")
def _(ml, X, yc, yr, Xh=None):
    m = ml.PoissonRegressor(alpha=0.1, max_iter=20).fit(X[:2000], _linear_pos_target(X[:2000], yr[:2000]))
    return _linear_reg_fit(m, X, yr, Xh)


@lane("x-glm-gamma")
def _(ml, X, yc, yr, Xh=None):
    m = ml.GammaRegressor(alpha=0.1, max_iter=20).fit(X[:2000], _linear_pos_target(X[:2000], yr[:2000]))
    return _linear_reg_fit(m, X, yr, Xh)


@lane("x-glm-tweedie")
def _(ml, X, yc, yr, Xh=None):
    m = ml.TweedieRegressor(power=1.5, alpha=0.1, max_iter=20).fit(X[:2000], _linear_pos_target(X[:2000], yr[:2000]))
    return _linear_reg_fit(m, X, yr, Xh)


_batch_decl(_rows_calls("predict", sl=slice(0, 256)), "x-glm-poisson", "x-glm-gamma", "x-glm-tweedie")


@lane("x-huber")
def _(ml, X, yc, yr, Xh=None):
    y = yr[:2000].copy()
    y[::17] = y[::17] + np.float32(25.0)  # planted outliers
    m = ml.HuberRegressor(max_iter=30).fit(X[:2000], y)
    f = _linear_reg_fit(m, X, yr, Xh)
    f["scale"] = _h(np.asarray([m.scale_], dtype=np.float32))
    return f


_batch_decl(_rows_calls("predict", sl=slice(0, 256)), "x-huber")


@lane("x-bayes-ridge")
def _(ml, X, yc, yr, Xh=None):
    m = ml.BayesianRidge().fit(X[:2000], yr[:2000])
    f = _linear_reg_fit(m, X, yr, Xh)
    f["hyper"] = _h(np.asarray([m.alpha_, m.lambda_], dtype=np.float32))
    return f


@lane("x-ard")
def _(ml, X, yc, yr, Xh=None):
    m = ml.ARDRegression(max_iter=50).fit(X[:2000], yr[:2000])
    f = _linear_reg_fit(m, X, yr, Xh)
    f["lambda"] = _h(m.lambda_)
    return f


_batch_decl(_rows_calls("predict", sl=slice(0, 256)), "x-bayes-ridge", "x-ard")


@lane("x-lars")
def _(ml, X, yc, yr, Xh=None):
    m = ml.Lars(n_nonzero_coefs=10).fit(X[:2000], yr[:2000])
    return _linear_reg_fit(m, X, yr, Xh)


@lane("x-lasso-lars")
def _(ml, X, yc, yr, Xh=None):
    m = ml.LassoLars(alpha=0.02).fit(X[:2000], yr[:2000])
    f = _linear_reg_fit(m, X, yr, Xh)
    f["active"] = _h(np.asarray(m.active_, dtype=np.int32))
    return f


_batch_decl(_rows_calls("predict", sl=slice(0, 256)), "x-lars", "x-lasso-lars")


@lane("x-quantile")
def _(ml, X, yc, yr, Xh=None):
    m = ml.QuantileRegressor(quantile=0.7, alpha=0.01, max_iter=300).fit(X[:2000], yr[:2000])
    return _linear_reg_fit(m, X, yr, Xh)


_batch_decl(_rows_calls("predict", sl=slice(0, 256)), "x-quantile")


def _linear_y3(X):
    """A three-class target from the fixture's own columns (3 and 4, which no
    fixture perturbs), cut at fixed thresholds."""
    s = X[:, 3] + np.float32(0.5) * X[:, 4]
    lo, hi = np.quantile(s, [1 / 3, 2 / 3])
    return ((s > lo).astype(np.int32) + (s > hi).astype(np.int32)).astype(np.int32)


@lane("x-perceptron")
def _(ml, X, yc, yr, Xh=None):
    m = ml.Perceptron(max_iter=5, tol=None, random_state=5).fit(X[:2000], _linear_y3(X[:2000]))
    return _linear_clf_fit(m, X, yc, Xh)


_batch_decl(_rows_calls("decision_function", sl=slice(0, 256)), "x-perceptron")


@lane("x-pa-clf")
def _(ml, X, yc, yr, Xh=None):
    m = ml.PassiveAggressiveClassifier(loss="squared_hinge", max_iter=5, tol=None, random_state=5).fit(X[:2000], yc[:2000])
    return _linear_clf_fit(m, X, yc, Xh)


@lane("x-pa-reg")
def _(ml, X, yc, yr, Xh=None):
    m = ml.PassiveAggressiveRegressor(max_iter=5, tol=None, random_state=5).fit(X[:2000], yr[:2000])
    return _linear_reg_fit(m, X, yr, Xh)


_batch_decl(_rows_calls("decision_function", sl=slice(0, 256)), "x-pa-clf")
_batch_decl(_rows_calls("predict", sl=slice(0, 256)), "x-pa-reg")


@lane("x-sgd-ocsvm")
def _(ml, X, yc, yr, Xh=None):
    m = ml.SGDOneClassSVM(nu=0.2, max_iter=5, tol=None, random_state=5).fit(X[:2000])
    return _fit(dict(coef=_h(m.coef_), offset=_h(m.offset_), decision=_h(m.decision_function(X[:256]))),
                m, lambda e: (e.decision_function(Xh[:256]), e.predict(Xh[:256])))


_batch_decl(_rows_calls("decision_function", sl=slice(0, 256)), "x-sgd-ocsvm")


@lane("x-ridge-clf")
def _(ml, X, yc, yr, Xh=None):
    m = ml.RidgeClassifier(alpha=3.0).fit(X[:2000], _linear_y3(X[:2000]))
    return _linear_clf_fit(m, X, yc, Xh)


_batch_decl(_rows_calls("decision_function", sl=slice(0, 256)), "x-ridge-clf")


@lane("x-ridge-cv")
def _(ml, X, yc, yr, Xh=None):
    m = ml.RidgeCV(alphas=(0.01, 0.3, 3.0, 30.0)).fit(X[:1000], yr[:1000])
    f = _linear_reg_fit(m, X, yr, Xh)
    f["choice"] = _h(np.asarray([m.alpha_, m.best_score_], dtype=np.float32))
    return f


_batch_decl(_rows_calls("predict", sl=slice(0, 256)), "x-ridge-cv")


@lane("x-lasso-cv")
def _(ml, X, yc, yr, Xh=None):
    m = ml.LassoCV(alphas=12, cv=3, max_iter=100).fit(X[:1500], yr[:1500])
    f = _linear_reg_fit(m, X, yr, Xh)
    f["path"] = _h(m.mse_path_, m.alphas_)
    return f


_batch_decl(_rows_calls("predict", sl=slice(0, 256)), "x-lasso-cv")


@lane("x-enet-cv")
def _(ml, X, yc, yr, Xh=None):
    m = ml.ElasticNetCV(l1_ratio=[0.2, 0.7], alphas=8, cv=3, max_iter=100).fit(X[:1500], yr[:1500])
    f = _linear_reg_fit(m, X, yr, Xh)
    f["path"] = _h(m.mse_path_, m.alphas_, np.asarray([m.alpha_, m.l1_ratio_], dtype=np.float32))
    return f


_batch_decl(_rows_calls("predict", sl=slice(0, 256)), "x-enet-cv")


@lane("x-logistic-cv")
def _(ml, X, yc, yr, Xh=None):
    m = ml.LogisticRegressionCV(Cs=4, cv=3, max_iter=15).fit(X[:1200], _linear_y3(X[:1200]))
    f = _linear_clf_fit(m, X, yc, Xh)
    f["scores"] = _h(*[m.scores_[k] for k in sorted(m.scores_)])
    return f


_batch_decl(_rows_calls("decision_function", sl=slice(0, 256)), "x-logistic-cv")


@lane("x-isotonic")
def _(ml, X, yc, yr, Xh=None):
    # column 3 carries ties on the `ties` fixture; the held-out queries fall
    # partly outside the fitted range, so the out-of-bounds NaN word is hashed
    m = ml.IsotonicRegression(y_min=-2.0).fit(X[:3000, 3], yr[:3000])
    # increasing='auto' picks the direction from the sign of Spearman's rho
    # (bindings/x_linear_native_door.mojo _xl_isotonic_fit -> x_linear_spearman_sign)
    ma = ml.IsotonicRegression(increasing="auto").fit(X[:3000, 3], yr[:3000])
    return _fit(dict(xt=_h(m.X_thresholds_), yt=_h(m.y_thresholds_), predict=_h(m.predict(X[:256, 3])),
                     auto=_h(np.asarray([int(bool(ma.increasing_))], dtype=np.int64), ma.y_thresholds_,
                             ma.predict(X[:256, 3]))),
                m, lambda e: (e.predict(Xh[:256, 3] * np.float32(1.5)),))


def _linear_weights(n):
    """Deterministic non-uniform sample weights in [0.25, 2.25), with zeros."""
    w = ((np.arange(n, dtype=np.int64) * 7919) % 97).astype(np.float32) / np.float32(48.0) + np.float32(0.25)
    w[::11] = np.float32(0.0)
    return w


@lane("x-glm-poisson-sw")
def _(ml, X, yc, yr, Xh=None):
    m = ml.PoissonRegressor(alpha=0.1, max_iter=20).fit(X[:2000], _linear_pos_target(X[:2000], yr[:2000]),
                                                       sample_weight=_linear_weights(2000))
    return _linear_reg_fit(m, X, yr, Xh)


_batch_decl(_rows_calls("predict", sl=slice(0, 256)), "x-glm-poisson-sw")


@lane("x-huber-sw")
def _(ml, X, yc, yr, Xh=None):
    y = yr[:2000].copy()
    y[::17] = y[::17] + np.float32(25.0)
    m = ml.HuberRegressor(max_iter=30).fit(X[:2000], y, sample_weight=_linear_weights(2000))
    f = _linear_reg_fit(m, X, yr, Xh)
    f["scale"] = _h(np.asarray([m.scale_], dtype=np.float32))
    return f


_batch_decl(_rows_calls("predict", sl=slice(0, 256)), "x-huber-sw")


@lane("x-quantile-sw")
def _(ml, X, yc, yr, Xh=None):
    m = ml.QuantileRegressor(quantile=0.7, alpha=0.01, max_iter=300).fit(X[:2000], yr[:2000],
                                                                         sample_weight=_linear_weights(2000))
    return _linear_reg_fit(m, X, yr, Xh)


_batch_decl(_rows_calls("predict", sl=slice(0, 256)), "x-quantile-sw")


@lane("x-sgd-clf-w")
def _(ml, X, yc, yr, Xh=None):
    y3 = _linear_y3(X[:2000])
    m = ml.SGDClassifier(loss="modified_huber", class_weight="balanced", max_iter=5, tol=None,
                         random_state=3).fit(X[:2000], y3, sample_weight=_linear_weights(2000))
    out = _linear_clf_fit(m, X, yc, Xh)
    # lane verify-strength-1, 2026-11-28: THE OBJECTIVE STOP. Every x-sgd lane fits 5 epochs at tol=None, which
    # switches the `n_iter_no_change` test off (x_linear/sgd.mojo:389-399 and its minibatch and device twins,
    # sgd.mojo:1327, sgd_end.mojo:109 and :199), so the only fits that could reach the stop were the generic
    # mechanism lanes' default SGD classes, and since their 8-iteration bound (generic.py `_generic_BOUNDS`) only
    # if five epochs in a row fail to improve within eight. Here the stop is reached by construction, not by the
    # data: with tol far above any objective, every epoch after the first counts as no improvement (the first
    # compares against the 3.0e38 start), so the fit stops after epoch n_iter_no_change + 1 = 4 of max_iter 40;
    # the check refuses a fit that ran to max_iter. 256 rows.
    try:
        s = ml.SGDClassifier(loss="log_loss", max_iter=40, tol=1.0e6, n_iter_no_change=3,
                             random_state=3).fit(X[:256], yc[:256])
    except ValueError as refusal:
        # a fixture kind on which the fit itself refuses (a non-finite weight): the same text on every device
        out["stop"] = "n/a:refused: " + str(refusal)[:160]
        return out
    if not 1 < int(s.n_iter_) < 40:
        raise RuntimeError(f"x-sgd-clf-w: the objective stop did not fire (n_iter_={int(s.n_iter_)} of 40)")
    out["stop"] = _h(s.coef_, s.intercept_, np.int32(s.n_iter_), s.decision_function(X[:64]))
    return out


@lane("x-sgd-reg-sw")
def _(ml, X, yc, yr, Xh=None):
    m = ml.SGDRegressor(max_iter=5, tol=None, random_state=3).fit(X[:2000], yr[:2000],
                                                                  sample_weight=_linear_weights(2000))
    out = _linear_reg_fit(m, X, yr, Xh)
    # lane verify-strength-1, 2026-11-28: THE ADAPTIVE RATE (x_linear/sgd.mojo:396 and its twins: when
    # n_iter_no_change epochs fail to improve, eta is divided by 5 while it is above 1e-6, and only then does the
    # fit stop). No lane set learning_rate="adaptive" on an SGD class. With tol far above any objective every
    # epoch after the first counts (see x-sgd-clf-w), so eta0 0.001 is divided at epochs 2 to 6 (2e-4 ... 3.2e-7)
    # and the fit stops at epoch 7 of max_iter 40: five divides and the stop, 256 rows. The check refuses a fit
    # that stopped before a divide or ran to max_iter. A fixture kind on which the fit itself refuses (a
    # non-finite weight: the product's ValueError) hashes that refusal, the same text on every device.
    try:
        a = ml.SGDRegressor(learning_rate="adaptive", eta0=0.001, max_iter=40, tol=1.0e6, n_iter_no_change=1,
                            random_state=3).fit(X[:256], yr[:256])
    except ValueError as refusal:
        out["adaptive"] = "n/a:refused: " + str(refusal)[:160]
        return out
    if not 2 < int(a.n_iter_) < 40:
        raise RuntimeError(f"x-sgd-reg-sw: the adaptive rate did not divide and stop (n_iter_={int(a.n_iter_)} of 40)")
    out["adaptive"] = _h(a.coef_, a.intercept_, np.int32(a.n_iter_), a.predict(X[:64]))
    return out


_batch_decl(_rows_calls("decision_function", sl=slice(0, 256)), "x-sgd-clf-w")
_batch_decl(_rows_calls("predict", sl=slice(0, 256)), "x-sgd-reg-sw")


@lane("x-ridge-clf-w")
def _(ml, X, yc, yr, Xh=None):
    m = ml.RidgeClassifier(alpha=3.0, class_weight="balanced").fit(X[:2000], _linear_y3(X[:2000]),
                                                                   sample_weight=_linear_weights(2000))
    return _linear_clf_fit(m, X, yc, Xh)


@lane("x-ridge-cv-sw")
def _(ml, X, yc, yr, Xh=None):
    m = ml.RidgeCV(alphas=(0.01, 0.3, 3.0, 30.0)).fit(X[:1000], yr[:1000], sample_weight=_linear_weights(1000))
    f = _linear_reg_fit(m, X, yr, Xh)
    f["choice"] = _h(np.asarray([m.alpha_, m.best_score_], dtype=np.float32))
    return f


_batch_decl(_rows_calls("decision_function", sl=slice(0, 256)), "x-ridge-clf-w")
_batch_decl(_rows_calls("predict", sl=slice(0, 256)), "x-ridge-cv-sw")


@lane("x-bayes-ridge-sw")
def _(ml, X, yc, yr, Xh=None):
    m = ml.BayesianRidge().fit(X[:2000], yr[:2000], sample_weight=_linear_weights(2000))
    f = _linear_reg_fit(m, X, yr, Xh)
    f["hyper"] = _h(np.asarray([m.alpha_, m.lambda_], dtype=np.float32))
    return f


_batch_decl(_rows_calls("predict", sl=slice(0, 256)), "x-bayes-ridge-sw")


@lane("x-logistic-cv-w")
def _(ml, X, yc, yr, Xh=None):
    m = ml.LogisticRegressionCV(Cs=4, cv=3, max_iter=15, class_weight="balanced").fit(
        X[:1200], _linear_y3(X[:1200]), sample_weight=_linear_weights(1200))
    f = _linear_clf_fit(m, X, yc, Xh)
    f["scores"] = _h(*[m.scores_[k] for k in sorted(m.scores_)])
    return f


_batch_decl(_rows_calls("decision_function", sl=slice(0, 256)), "x-logistic-cv-w")


@lane("x-lasso-lars-pos")
def _(ml, X, yc, yr, Xh=None):
    m = ml.LassoLars(alpha=0.02, positive=True).fit(X[:2000], yr[:2000])
    f = _linear_reg_fit(m, X, yr, Xh)
    f["active"] = _h(np.asarray(m.active_, dtype=np.int32))
    return f


_batch_decl(_rows_calls("predict", sl=slice(0, 256)), "x-lasso-lars-pos")


@lane("x-lasso-cv-pos")
def _(ml, X, yc, yr, Xh=None):
    m = ml.LassoCV(alphas=12, cv=3, max_iter=100, positive=True).fit(X[:1500], yr[:1500])
    f = _linear_reg_fit(m, X, yr, Xh)
    f["path"] = _h(m.mse_path_, m.alphas_)
    return f


_batch_decl(_rows_calls("predict", sl=slice(0, 256)), "x-lasso-cv-pos")

_batch_decl(_rows_calls("predict", prep=lambda X: X[:256, 3] * np.float32(1.5)), "x-isotonic", revision="expansion-batch-2026-09-28-v1")
