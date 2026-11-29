# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# THE PREP LANE'S IDENTITY LANES.
#
# Owned by the `prep` expansion lane. tools/identity_break.py executes this
# file in ITS OWN namespace after every helper and registry exists
# (`_load_lane_fragments`), so a lane here is written exactly like a lane there:
#
#     @lane("prep-example")
#     def _(ml, X, yc, yr, Xh=None):
#         m = ml.Example().fit(X)
#         return _fit(dict(out=_h(m.transform(X[:256]))), m, lambda e: (e.transform(Xh[:256]),))
#
#     _batch_decl(_rows_calls("transform", sl=slice(0, 256)), "prep-example")
#
# Rules the loader enforces: spell every lane name literally; add only your
# own lanes (to LANES and the per-lane registries); rebind no existing name;
# prefix your own helpers with `_prep_`. No imports are needed: np, _h,
# _fit, _rows_calls and the rest are this module's.


def _prep_transformer(m, X, Xh, **attrs):
    parts = {k: _h(getattr(m, k)) for k in attrs.get("attrs", ())}
    parts["transform"] = _h(m.transform(X[:256]))
    return _fit(parts, m, lambda e: (e.transform(Xh[:256]),))


@lane("x-prep-robust-scaler")
def _(ml, X, yc, yr, Xh=None):
    m = ml.RobustScaler().fit(X)
    return _prep_transformer(m, X, Xh, attrs=("center_", "scale_"))


@lane("x-prep-robust-scaler-unit-variance")
def _(ml, X, yc, yr, Xh=None):
    m = ml.RobustScaler(unit_variance=True, quantile_range=(10.0, 90.0)).fit(X)
    return _prep_transformer(m, X, Xh, attrs=("center_", "scale_"))


@lane("x-prep-maxabs-scaler")
def _(ml, X, yc, yr, Xh=None):
    m = ml.MaxAbsScaler().fit(X)
    return _prep_transformer(m, X, Xh, attrs=("scale_",))


_batch_decl(_rows_calls("transform", sl=slice(0, 256)), "x-prep-robust-scaler", "x-prep-maxabs-scaler",
            "x-prep-robust-scaler-unit-variance")


def _prep_categorical(X):
    """A few categories per column, ties everywhere, -1 from the denormal rows."""
    return np.clip(np.floor(X), -4, 4).astype(np.float32)


@lane("x-prep-ordinal-encoder")
def _(ml, X, yc, yr, Xh=None):
    Xq, Xhq = _prep_categorical(X), _prep_categorical(Xh)
    m = ml.OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1).fit(Xq)
    parts = {f"cat{j}": _h(c) for j, c in enumerate(m.categories_)}
    parts["transform"] = _h(m.transform(Xq[:256]))
    return _fit(parts, m, lambda e: (e.transform(Xhq[:256]),))


@lane("x-prep-onehot-encoder")
def _(ml, X, yc, yr, Xh=None):
    Xq, Xhq = _prep_categorical(X), _prep_categorical(Xh)
    m = ml.OneHotEncoder(handle_unknown="ignore", drop="if_binary").fit(Xq)
    parts = {f"cat{j}": _h(c) for j, c in enumerate(m.categories_)}
    parts["transform"] = _h(m.transform(Xq[:256]))
    return _fit(parts, m, lambda e: (e.transform(Xhq[:256]),))


_batch_decl(_rows_calls("transform", sl=slice(0, 256), prep=_prep_categorical),
            "x-prep-ordinal-encoder", "x-prep-onehot-encoder")


def _prep_categorical_nan(X):
    """The categorical fixture with NaN every 9th entry of column 0."""
    Xq = _prep_categorical(X)
    Xq[::9, 0] = np.nan
    return Xq


@lane("x-prep-encoder-options")
def _(ml, X, yc, yr, Xh=None):
    """OrdinalEncoder encoded_missing_value and inverse_transform,
    OneHotEncoder inverse_transform (drop, unknown blocks)."""
    Xq, Xhq = _prep_categorical_nan(X), _prep_categorical_nan(Xh)
    parts = {}
    for j, kw in enumerate((dict(), dict(encoded_missing_value=-3),
                            dict(handle_unknown="use_encoded_value", unknown_value=-1))):
        m = ml.OrdinalEncoder(**kw).fit(Xq[:1000])
        Z = m.transform(Xq[:256] if j < 2 else Xhq[:256])
        parts[f"ord{j}"] = _h(Z, m.inverse_transform(Z))
    for j, kw in enumerate((dict(handle_unknown="ignore"), dict(drop="first"),
                            dict(drop="if_binary", handle_unknown="ignore"))):
        m = ml.OneHotEncoder(**kw).fit(Xq[:1000])
        Z = m.transform(Xq[:256] if j == 1 else Xhq[:256])
        parts[f"ohe{j}"] = _h(m.inverse_transform(Z))
    m = ml.OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-2).fit(Xq)
    return _fit(parts, m, lambda e: (e.transform(Xhq[:256]),))


_batch_decl(_rows_calls("transform", sl=slice(0, 256), prep=_prep_categorical_nan), "x-prep-encoder-options")


@lane("x-prep-encoder-categories")
def _(ml, X, yc, yr, Xh=None):
    """OrdinalEncoder / OneHotEncoder categories=<list>: per column the
    training values' sorted distinct set with one value dropped and one never
    seen added (NaN kept last), so both the unknown and the unused paths run."""
    Xq, Xhq = _prep_categorical_nan(X), _prep_categorical_nan(Xh)
    cats = []
    for j in range(Xq.shape[1]):
        u = np.unique(Xq[:, j])
        num = [float(v) for v in u if v == v]
        num = sorted(num[:1] + num[2:] + [float(np.float32(max(num) + 7.5))])
        cats.append(num + ([float("nan")] if np.isnan(u).any() else []))
    parts = {}
    for j, kw in enumerate((dict(handle_unknown="use_encoded_value", unknown_value=-1),
                            dict(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-2))):
        m = ml.OrdinalEncoder(categories=cats, **kw).fit(Xq[:1000])
        Z = m.transform(Xhq[:256])
        parts[f"ord{j}"] = _h(*m.categories_, Z, m.inverse_transform(Z))
    for j, kw in enumerate((dict(handle_unknown="ignore"), dict(drop="first", handle_unknown="ignore"))):
        m = ml.OneHotEncoder(categories=cats, **kw).fit(Xq[:1000])
        Z = m.transform(Xhq[:256])
        parts[f"ohe{j}"] = _h(Z, m.inverse_transform(Z))
    m = ml.OneHotEncoder(categories=cats, handle_unknown="ignore").fit(Xq)
    return _fit(parts, m, lambda e: (e.transform(Xhq[:256]),))


_batch_decl(_rows_calls("transform", sl=slice(0, 256), prep=_prep_categorical_nan), "x-prep-encoder-categories")


@lane("x-prep-target-encoder")
def _(ml, X, yc, yr, Xh=None):
    Xq, Xhq = _prep_categorical(X), _prep_categorical(Xh)
    m = ml.TargetEncoder(random_state=3)
    cross = m.fit_transform(Xq, yr)
    mb = ml.TargetEncoder(random_state=3)
    cross_b = mb.fit_transform(Xq, yc)
    parts = dict(cross=_h(cross), cross_binary=_h(cross_b), mean=_h(m.target_mean_),
                 enc=_h(*m.encodings_), transform=_h(m.transform(Xq[:256])))
    return _fit(parts, m, lambda e: (e.transform(Xhq[:256]),))


_batch_decl(_rows_calls("transform", sl=slice(0, 256), prep=_prep_categorical), "x-prep-target-encoder")


def _prep_with_nan(X):
    """Every 7th entry missing (a fixed pattern), plus the tie-heavy rounding
    most_frequent and median read."""
    Xm = np.round(X * 2).astype(np.float32)
    Xm.reshape(-1)[::7] = np.nan
    return Xm


@lane("x-prep-simple-imputer")
def _(ml, X, yc, yr, Xh=None):
    Xm, Xhm = _prep_with_nan(X), _prep_with_nan(Xh)
    parts = {}
    for s in ("mean", "median", "most_frequent"):
        m = ml.SimpleImputer(strategy=s).fit(Xm)
        parts[s] = _h(m.statistics_)
        parts[s + "_t"] = _h(m.transform(Xm[:256]))
    m = ml.SimpleImputer(strategy="median").fit(Xm)
    return _fit(parts, m, lambda e: (e.transform(Xhm[:256]),))


@lane("x-prep-simple-imputer-indicator")
def _(ml, X, yc, yr, Xh=None):
    Xm, Xhm = _prep_with_nan(X), _prep_with_nan(Xh)
    m = ml.SimpleImputer(strategy="mean", add_indicator=True).fit(Xm)
    return _fit(dict(transform=_h(m.transform(Xm[:256]))), m, lambda e: (e.transform(Xhm[:256]),))


_batch_decl(_rows_calls("transform", sl=slice(0, 256), prep=_prep_with_nan), "x-prep-simple-imputer",
            "x-prep-simple-imputer-indicator")


@lane("x-prep-kbins")
def _(ml, X, yc, yr, Xh=None):
    parts = {}
    for s in ("uniform", "quantile", "kmeans"):
        m = ml.KBinsDiscretizer(n_bins=6, encode="ordinal", strategy=s).fit(X[:2000])
        parts[s] = _h(*m.bin_edges_)
        parts[s + "_t"] = _h(m.transform(X[:256]))
    lin = ml.KBinsDiscretizer(n_bins=4, strategy="quantile", quantile_method="linear").fit(X)
    parts["linear_onehot"] = _h(lin.transform(X[:256]))
    m = ml.KBinsDiscretizer(n_bins=5, encode="onehot-dense").fit(X)
    parts["default"] = _h(*m.bin_edges_)
    return _fit(parts, m, lambda e: (e.transform(Xh[:256]),))


_batch_decl(_rows_calls("transform", sl=slice(0, 256)), "x-prep-kbins")


def _prep_clf(m, X, Xh, attrs):
    parts = {k: _h(getattr(m, k)) for k in attrs}
    parts["predict"] = _h(m.predict(X[:256]))
    parts["proba"] = _h(m.predict_proba(X[:256]))
    parts["log_proba"] = _h(m.predict_log_proba(X[:256]))
    return _fit(parts, m, lambda e: (e.predict(Xh[:256]), e.predict_proba(Xh[:256])))


def _prep_abs(X):
    return np.abs(X).astype(np.float32)


@lane("x-prep-gaussian-nb")
def _(ml, X, yc, yr, Xh=None):
    m = ml.GaussianNB().fit(X, yc)
    return _prep_clf(m, X, Xh, ("theta_", "var_", "class_prior_"))


@lane("x-prep-multinomial-nb")
def _(ml, X, yc, yr, Xh=None):
    m = ml.MultinomialNB(alpha=0.5).fit(_prep_abs(X), yc)
    return _prep_clf(m, _prep_abs(X), _prep_abs(Xh), ("feature_count_", "feature_log_prob_", "class_log_prior_"))


@lane("x-prep-bernoulli-nb")
def _(ml, X, yc, yr, Xh=None):
    m = ml.BernoulliNB(binarize=0.25).fit(X, yc)
    return _prep_clf(m, X, Xh, ("feature_count_", "feature_log_prob_", "class_log_prior_"))


_batch_decl(_rows_calls("predict", "predict_proba", sl=slice(0, 256)), "x-prep-gaussian-nb", "x-prep-bernoulli-nb")
_batch_decl(_rows_calls("predict", "predict_proba", sl=slice(0, 256), prep=_prep_abs), "x-prep-multinomial-nb")


def _prep_three_class(X, yr):
    """A three-class target from the regression target's terciles (numpy's
    quantile, the same bytes on every box), so the discriminant lanes run
    their multiclass path."""
    lo, hi = np.quantile(yr, [1 / 3, 2 / 3])
    return np.where(yr < lo, 0, np.where(yr < hi, 1, 2)).astype(np.int32)


@lane("x-prep-lda")
def _(ml, X, yc, yr, Xh=None):
    y3 = _prep_three_class(X, yr)
    m = ml.LinearDiscriminantAnalysis().fit(X, y3)
    parts = dict(coef=_h(m.coef_), intercept=_h(m.intercept_), scal=_h(m.scalings_),
                 evr=_h(m.explained_variance_ratio_), transform=_h(m.transform(X[:256])),
                 predict=_h(m.predict(X[:256])), proba=_h(m.predict_proba(X[:256])))
    mb = ml.LinearDiscriminantAnalysis().fit(X, yc)
    parts["binary_decision"] = _h(mb.decision_function(X[:256]))
    return _fit(parts, m, lambda e: (e.predict_proba(Xh[:256]), e.transform(Xh[:256])))


@lane("x-prep-qda")
def _(ml, X, yc, yr, Xh=None):
    y3 = _prep_three_class(X, yr)
    m = ml.QuadraticDiscriminantAnalysis(reg_param=0.01).fit(X, y3)
    parts = dict(scal=_h(*m.scalings_), rot=_h(*m.rotations_), predict=_h(m.predict(X[:256])),
                 proba=_h(m.predict_proba(X[:256])))
    m0 = ml.QuadraticDiscriminantAnalysis(reg_param=0.05).fit(X, yc)
    parts["binary_decision"] = _h(m0.decision_function(X[:256]))
    return _fit(parts, m, lambda e: (e.predict(Xh[:256]), e.predict_proba(Xh[:256])))


_batch_decl(_rows_calls("predict", "predict_proba", sl=slice(0, 256)), "x-prep-lda", "x-prep-qda")


@lane("x-prep-da-solvers")
@floor(rows=(4097, "4097 rows is three XB = 2048 blocks of the tiled discriminant Gram and class covariances "
                  "(x_prep/gram_blocked.mojo:29, n > XB is the blocked order) for every LDA/QDA solver arm; cut"
                  " from 20000 on 2026-11-05, lane/slow-verification-lanes, to bring the lane near 5 s"))
def _(ml, X, yc, yr, Xh=None):
    """LinearDiscriminantAnalysis solver 'lsqr' / 'eigen' with shrinkage None,
    'auto' (Ledoit-Wolf) and a constant, store_covariance; QDA solver 'eigen'
    with shrinkage and store_covariance."""
    # three XB = 2048 row blocks (x_prep/blocked.mojo:30), the last one ragged, so the
    # blocked partials and their ordered fold still run (2026-11-05, lane/slow-verification-lanes;
    # was the whole 20000-row fixture)
    rows = 4500
    Z, yc, yr = X[:rows], yc[:rows], yr[:rows]
    y3 = _prep_three_class(Z, yr)
    parts = {}
    for j, kw in enumerate((dict(solver="lsqr"), dict(solver="lsqr", shrinkage="auto"),
                            dict(solver="eigen", shrinkage=0.25), dict(solver="svd", store_covariance=True))):
        m = ml.LinearDiscriminantAnalysis(**kw).fit(Z, y3)
        parts[f"lda{j}"] = _h(m.covariance_, m.coef_, m.intercept_, m.predict_proba(Z[:256]))
    # (the eigen / QDA arms take a constant shrinkage: the dupes fixture's classes are
    # singular, and 'auto' can land within an ulp of the reference's refusal)
    me = ml.LinearDiscriminantAnalysis(solver="eigen", shrinkage=0.5).fit(Z, yc)
    parts["eigen_binary"] = _h(me.coef_, me.explained_variance_ratio_, me.transform(Z[:256]))
    for j, kw in enumerate((dict(solver="eigen", shrinkage=0.3, store_covariance=True),
                            dict(solver="svd", reg_param=0.05, store_covariance=True))):
        q = ml.QuadraticDiscriminantAnalysis(**kw).fit(Z, y3)
        parts[f"qda{j}"] = _h(*q.covariance_, q.predict_proba(Z[:256]))
    m = ml.LinearDiscriminantAnalysis(solver="eigen", shrinkage=0.25).fit(Z, y3)
    return _fit(parts, m, lambda e: (e.predict_proba(Xh[:256]), e.transform(Xh[:256])))


_batch_decl(_rows_calls("predict", "predict_proba", sl=slice(0, 256)), "x-prep-da-solvers")


@lane("x-prep-nb-weights")
@floor(rows=(4097, "4097 rows keeps the weighted naive Bayes class sums in three XB = 2048 row blocks "
                  "(x_prep/blocked.mojo:18, the blocked order is for n > XB) for Gaussian, multinomial, "
                  "complement, Bernoulli and categorical; cut from 20000 on 2026-11-05, lane/slow-verification-"
                  "lanes"))
def _(ml, X, yc, yr, Xh=None):
    """sample_weight for every naive Bayes classifier; CategoricalNB min_categories."""
    # three XB = 2048 row blocks (x_prep/blocked.mojo:30), the last one ragged, so the
    # blocked partials and their ordered fold still run (2026-11-05, lane/slow-verification-lanes;
    # was the whole 20000-row fixture)
    rows = 4500
    Z, yc, yr = X[:rows], yc[:rows], yr[:rows]
    y3 = _prep_three_class(Z, yr)
    w = (np.abs(Z[:, 0]) * 2 + 0.25).astype(np.float32)
    parts = {}
    g = ml.GaussianNB().fit(Z, y3, sample_weight=w)
    parts["gnb"] = _h(g.theta_, g.var_, g.class_count_, g.predict_proba(Z[:256]))
    Xa = _prep_abs(Z)
    for nm in ("MultinomialNB", "ComplementNB", "BernoulliNB"):
        m = getattr(ml, nm)().fit(Xa if nm != "BernoulliNB" else Z, y3, sample_weight=w)
        parts[nm] = _h(m.feature_count_, m.class_count_, m.feature_log_prob_)
    Xc = _prep_cat_codes(Z)
    c = ml.CategoricalNB(min_categories=7).fit(Xc, y3, sample_weight=w)
    parts["cat"] = _h(*c.feature_log_prob_, c.class_count_, c.predict_proba(Xc[:256]))
    return _fit(parts, g, lambda e: (e.predict_proba(Xh[:256]),))


_batch_decl(_rows_calls("predict", "predict_proba", sl=slice(0, 256)), "x-prep-nb-weights")


@lane("x-prep-quantile-transformer")
def _(ml, X, yc, yr, Xh=None):
    m = ml.QuantileTransformer(n_quantiles=200, random_state=5).fit(X)
    mn = ml.QuantileTransformer(n_quantiles=64, output_distribution="normal", subsample=4000,
                                random_state=5).fit(X)
    parts = dict(q=_h(m.quantiles_), transform=_h(m.transform(X[:256])), qn=_h(mn.quantiles_),
                 normal=_h(mn.transform(X[:256])))
    return _fit(parts, mn, lambda e: (e.transform(Xh[:256]),))


_batch_decl(_rows_calls("transform", sl=slice(0, 256)), "x-prep-quantile-transformer")


@lane("x-prep-power-transformer")
def _(ml, X, yc, yr, Xh=None):
    m = ml.PowerTransformer().fit(X[:2000])
    Xp = np.abs(X[:2000]) + np.float32(0.5)
    mb = ml.PowerTransformer(method="box-cox", standardize=False).fit(Xp)
    parts = dict(lam=_h(m.lambdas_), transform=_h(m.transform(X[:256])), lam_bc=_h(mb.lambdas_),
                 bc=_h(mb.transform(Xp[:256])))
    return _fit(parts, m, lambda e: (e.transform(Xh[:256]),))


_batch_decl(_rows_calls("transform", sl=slice(0, 256)), "x-prep-power-transformer")


@lane("x-prep-inverse-transforms")
def _(ml, X, yc, yr, Xh=None):
    """inverse_transform of QuantileTransformer (uniform, normal) and
    PowerTransformer (yeo-johnson standardized, box-cox raw), on each one's
    own transform output and on a grid through the bounds."""
    grid = np.linspace(-6, 6, 97, dtype=np.float32)
    G = np.tile(grid[:, None], (1, X.shape[1]))
    G[::7, 0] = np.nan
    mu = ml.QuantileTransformer(n_quantiles=200, random_state=5).fit(X)
    mn = ml.QuantileTransformer(n_quantiles=64, output_distribution="normal", random_state=5).fit(X)
    my = ml.PowerTransformer().fit(X[:2000])
    Xp = np.abs(X[:2000]) + np.float32(0.5)
    mb = ml.PowerTransformer(method="box-cox", standardize=False).fit(Xp)
    Gu = np.clip(G, 0, 1) * np.float32(1.0)
    parts = dict(qu=_h(mu.inverse_transform(mu.transform(X[:256]))), qu_grid=_h(mu.inverse_transform(Gu)),
                 qn=_h(mn.inverse_transform(mn.transform(X[:256]))), qn_grid=_h(mn.inverse_transform(G)),
                 yj=_h(my.inverse_transform(my.transform(X[:256]))), yj_grid=_h(my.inverse_transform(G)),
                 bc=_h(mb.inverse_transform(mb.transform(Xp[:256]))), bc_grid=_h(mb.inverse_transform(G)))
    kb = ml.KBinsDiscretizer(n_bins=6, encode="ordinal", strategy="kmeans").fit(X[:2000])
    parts["kbins"] = _h(kb.inverse_transform(kb.transform(X[:256])))
    ko = ml.KBinsDiscretizer(n_bins=5, encode="onehot-dense").fit(X)
    parts["kbins_onehot"] = _h(ko.inverse_transform(ko.transform(X[:256])))
    y, yh = _prep_labels(X), _prep_labels(Xh)
    lb = ml.LabelBinarizer(neg_label=-1, pos_label=2).fit(y)
    K = np.asarray(lb.classes_).size
    Y = np.tile(X[:256], (1, K // X.shape[1] + 1))[:, :K]
    parts["labels"] = _h(lb.inverse_transform(lb.transform(y[:256])), lb.inverse_transform(Y))
    lb2 = ml.LabelBinarizer().fit(yc)
    # Four rows cover the binary two-column read window even on base.
    # Assertion-only: preserve the existing returned reference hashes.
    binary_scores = np.array([[99, 0], [-99, 0.5], [0, 0.75], [1, 1]], dtype=np.float32)
    binary_expected = np.asarray(lb2.classes_)[[0, 0, 1, 1]]
    np.testing.assert_array_equal(lb2.inverse_transform(binary_scores), binary_expected)
    np.testing.assert_array_equal(lb2.inverse_transform(binary_scores[:, 1:]), binary_expected)
    parts["labels_binary"] = _h(lb2.inverse_transform(X[:256, :1]), lb2.inverse_transform(X[:256, :1], threshold=0.3))
    return _fit(parts, mn, lambda e: (e.inverse_transform(Xh[:256]),))


_batch_decl(_rows_calls("inverse_transform", sl=slice(0, 256)), "x-prep-inverse-transforms")


@lane("x-prep-normalizer")
def _(ml, X, yc, yr, Xh=None):
    parts = {nm: _h(ml.Normalizer(norm=nm).fit(X).transform(X[:256])) for nm in ("l1", "l2", "max")}
    m = ml.Normalizer().fit(X)
    return _fit(parts, m, lambda e: (e.transform(Xh[:256]),))


_batch_decl(_rows_calls("transform", sl=slice(0, 256)), "x-prep-normalizer")


@lane("x-prep-polynomial-features")
def _(ml, X, yc, yr, Xh=None):
    m = ml.PolynomialFeatures(degree=3).fit(X[:, :6])
    mi = ml.PolynomialFeatures(degree=(2, 3), interaction_only=True, include_bias=False).fit(X)
    parts = dict(transform=_h(m.transform(X[:256, :6])), powers=_h(m.powers_), inter=_h(mi.transform(X[:256])))
    return _fit(parts, m, lambda e: (e.transform(Xh[:256, :6]),))


def _prep_first_six(X):
    return X[:, :6]


_batch_decl(_rows_calls("transform", sl=slice(0, 256), prep=_prep_first_six), "x-prep-polynomial-features")


@lane("x-prep-spline-transformer")
def _(ml, X, yc, yr, Xh=None):
    m = ml.SplineTransformer().fit(X)
    mq = ml.SplineTransformer(n_knots=6, degree=2, knots="quantile", extrapolation="continue",
                              include_bias=False).fit(X)
    parts = dict(knots=_h(*m.bsplines_), transform=_h(m.transform(X[:256])), q=_h(mq.transform(X[:256])))
    return _fit(parts, m, lambda e: (e.transform(Xh[:256]),))


_batch_decl(_rows_calls("transform", sl=slice(0, 256)), "x-prep-spline-transformer")


@lane("x-prep-binarizer")
def _(ml, X, yc, yr, Xh=None):
    m = ml.Binarizer(threshold=0.3).fit(X)
    parts = dict(transform=_h(m.transform(X[:256])), zero=_h(ml.Binarizer().fit(X).transform(X[:256])))
    return _fit(parts, m, lambda e: (e.transform(Xh[:256]),))


_batch_decl(_rows_calls("transform", sl=slice(0, 256)), "x-prep-binarizer")


def _prep_labels(X):
    """Integer labels with gaps and ties, from the fixture's first column."""
    return (np.clip(np.floor(X[:, 0] * 3), -9, 9) * 7).astype(np.int64)


@lane("x-prep-label-encoder")
def _(ml, X, yc, yr, Xh=None):
    y, yh = _prep_labels(X), _prep_labels(Xh)
    m = ml.LabelEncoder().fit(y)
    parts = dict(classes=_h(m.classes_), transform=_h(m.transform(y[:256])),
                 floats=_h(ml.LabelEncoder().fit_transform(yr[:256])))
    known = np.isin(yh, np.asarray(m.classes_))
    return _fit(parts, m, lambda e: (e.transform(yh[known][:256]),))


@lane("x-prep-label-binarizer")
def _(ml, X, yc, yr, Xh=None):
    y, yh = _prep_labels(X), _prep_labels(Xh)
    m = ml.LabelBinarizer(neg_label=-1, pos_label=2).fit(y)
    parts = dict(classes=_h(m.classes_), transform=_h(m.transform(y[:256])),
                 binary=_h(ml.LabelBinarizer().fit(yc).transform(yc[:256])))
    return _fit(parts, m, lambda e: (e.transform(yh[:256]),))


def _prep_multilabel(X):
    """Rows of 0..3 labels each (columns 0-2 over a threshold give labels
    from column 5's integer part), so empty rows, repeats and unseen labels occur."""
    base = np.clip(np.floor(X[:, 5] * 2), -3, 3).astype(np.int64)
    return [[int(base[i]) + j for j in range(3) if X[i, j] > 0.2] for i in range(X.shape[0])]


@lane("x-prep-multilabel-binarizer")
def _(ml, X, yc, yr, Xh=None):
    ys, yhs = _prep_multilabel(X), _prep_multilabel(Xh)
    m = ml.MultiLabelBinarizer().fit(ys)
    parts = dict(classes=_h(m.classes_), transform=_h(m.transform(ys[:256])))
    return _fit(parts, m, lambda e: (e.transform(yhs[:256]),))


@lane("x-prep-iterative-imputer")
def _(ml, X, yc, yr, Xh=None):
    Xm, Xhm = _prep_with_nan(X[:3000, :8]), _prep_with_nan(Xh[:3000, :8])
    m = ml.IterativeImputer(max_iter=4, min_value=-5.0, max_value=5.0)
    out = m.fit_transform(Xm)
    md = ml.IterativeImputer(max_iter=2, imputation_order="descending", initial_strategy="median")
    parts = dict(fit=_h(out), n_iter=_h(np.array([m.n_iter_])), desc=_h(md.fit_transform(Xm)))
    return _fit(parts, m, lambda e: (e.transform(Xhm[:256]),))


def _prep_nan_first_eight(X):
    return _prep_with_nan(X[:, :8])


_batch_decl(_rows_calls("transform", sl=slice(0, 256), prep=_prep_nan_first_eight), "x-prep-iterative-imputer")


@lane("x-prep-variance-threshold")
def _(ml, X, yc, yr, Xh=None):
    m = ml.VarianceThreshold().fit(X)
    mt = ml.VarianceThreshold(threshold=0.3).fit(X)
    parts = dict(var=_h(m.variances_), transform=_h(m.transform(X[:256])), t=_h(np.array(mt.get_support())))
    return _fit(parts, m, lambda e: (e.transform(Xh[:256]),))


_batch_decl(_rows_calls("transform", sl=slice(0, 256)), "x-prep-variance-threshold")


@lane("x-prep-select-kbest")
def _(ml, X, yc, yr, Xh=None):
    y3 = _prep_three_class(X, yr)
    fc, pc = ml.f_classif(X, y3)
    fr, prv = ml.f_regression(X, yr)
    c2, pc2 = ml.chi2(np.abs(X), y3)
    m = ml.SelectKBest(k=5).fit(X, y3)
    parts = dict(fc=_h(fc, pc), fr=_h(fr, prv), c2=_h(c2, pc2), support=_h(np.array(m.get_support())),
                 transform=_h(m.transform(X[:256])))
    return _fit(parts, m, lambda e: (e.transform(Xh[:256]),))


_batch_decl(_rows_calls("transform", sl=slice(0, 256)), "x-prep-select-kbest")


@lane("x-prep-mutual-info")
def _(ml, X, yc, yr, Xh=None):
    Xs, y3 = X[:1500], _prep_three_class(X, yr)[:1500]
    mc = ml.mutual_info_classif(Xs, y3, random_state=4)
    mr = ml.mutual_info_regression(Xs, yr[:1500], random_state=4, n_neighbors=5)
    m = ml.SelectKBest(ml.mutual_info_regression, k=4).fit(Xs, yr[:1500])
    parts = dict(classif=_h(mc), regression=_h(mr), support=_h(np.array(m.get_support())))
    return _fit(parts, m, lambda e: (e.transform(Xh[:256]),))


@lane("x-prep-mi-discrete")
def _(ml, X, yc, yr, Xh=None):
    """mutual_info with discrete features: the contingency estimator
    (discrete feature, classes), Ross's with a feature's categories as the
    classes (discrete feature, continuous target) and the continuous columns
    of a mixed mask, by mask, by indices and all-discrete; SelectKBest with
    the built-in mutual_info_classif. Revised 2026-10-25 (lane
    verify-lane-contracts-20261025): the selector took a lambda score_func,
    which the native owner refuses, and the lane read REFUSED."""
    Xs, y3, ys = X[:1200, :6], _prep_three_class(X, yr)[:1200], yr[:1200]
    Xm = np.array(Xs, dtype=np.float32)
    Xm[:, :3] = _prep_categorical(Xs[:, :3])
    parts = {}
    for j, df in enumerate(([0, 1, 2], np.array([True, True, True, False, False, False]), [-6, 1])):
        parts[f"c{j}"] = _h(ml.mutual_info_classif(Xm, y3, discrete_features=df, random_state=3))
        parts[f"r{j}"] = _h(ml.mutual_info_regression(Xm, ys, discrete_features=df, random_state=3, n_neighbors=4))
    Xd = Xm[:, :3]
    parts["dd"] = _h(ml.mutual_info_classif(Xd, y3, discrete_features=True))
    parts["dc"] = _h(ml.mutual_info_regression(Xd, ys, discrete_features=True))
    # SelectKBest takes only the built-in score functions (a user callable is
    # refused: no Python callback in the runtime, 2026-10-25), so the selector
    # runs mutual_info_classif with its defaults on the same mixed matrix.
    m = ml.SelectKBest(ml.mutual_info_classif, k=3).fit(Xm, y3)
    parts["support"] = _h(np.array(m.get_support()))
    return _fit(parts, m, lambda e: (e.transform(np.array(Xh[:256, :6], dtype=np.float32)),))


@lane("x-prep-rfe")
@floor(rows=(4097, "4097 rows keeps every RFE round's LinearDiscriminantAnalysis Gram in three XB = 2048 blocks "
                  "(x_prep/gram_blocked.mojo:29, blocked for n > XB) while the feature eliminations 16 -> 5 are"
                  " unchanged; cut from 20000 on 2026-11-05, lane/slow-verification-lanes"))
def _(ml, X, yc, yr, Xh=None):
    # three XB = 2048 row blocks (x_prep/blocked.mojo:30), the last one ragged, so the
    # blocked partials and their ordered fold still run (2026-11-05, lane/slow-verification-lanes;
    # was the whole 20000-row fixture)
    rows = 4500
    Z, yc, yr = X[:rows], yc[:rows], yr[:rows]
    y3 = _prep_three_class(Z, yr)
    m = ml.RFE(ml.LinearDiscriminantAnalysis(), n_features_to_select=5, step=3).fit(Z, y3)
    # lane w3-fix-9-s5 (2026-11-25): ranking, support, labels and the copied columns are integer or input words, so
    # no fault in the computation moved the lane; the final estimator's coefficients are digested too.
    parts = dict(ranking=_h(m.ranking_), support=_h(np.array(m.support_)), predict=_h(m.predict(Z[:256])),
                 transform=_h(m.transform(Z[:256])), coef=_h(m.estimator_.coef_))
    return _fit(parts, m, lambda e: (e.predict(Xh[:256]), e.transform(Xh[:256])))


_batch_decl(_rows_calls("predict", "transform", sl=slice(0, 256)), "x-prep-rfe")


@lane("x-prep-rfe-no-round")
def _(ml, X, yc, yr, Xh=None):
    """Lane mf-member8 (2026-11-23): RFE with no elimination round (n_features_to_select = n_features) over the
    estimators that are fit + export members only (NearestNeighbors, RadiusNeighbors, OPTICS, MDS,
    SpectralEmbedding): the final estimator's fitted arrays, the all-ones support and ranking, and the transform.
    Light: 96 rows of 5 features. AffinityPropagation's cluster_centers_ as importance_getter (one round)."""
    Z = np.array(X[:96, :5], dtype=np.float32)
    t = np.array(yr[:96], dtype=np.float32)
    parts = {}
    cases = (
        ("nn", ml.NearestNeighbors(n_neighbors=3), ("_index",)),
        ("radius", ml.RadiusNeighbors(radius=1.5), ("_index",)),
        ("optics", ml.OPTICS(min_samples=5), ("reachability_", "ordering_", "core_distances_", "labels_")),
        ("mds", ml.MDS(n_components=2, random_state=0, n_init=1, max_iter=40), ("embedding_",)),
        ("se", ml.SpectralEmbedding(n_components=2, random_state=0), ("embedding_",)),
    )
    for key, est, names in cases:
        m = ml.RFE(est, n_features_to_select=5).fit(Z, t)
        parts[key + "_ranking"] = _h(m.ranking_)
        for name in names:
            parts[key + "_" + name] = _h(getattr(m.estimator_, name))
        parts[key + "_transform"] = _h(m.transform(Z[:32]))
    ap = ml.RFE(ml.AffinityPropagation(random_state=0), n_features_to_select=3,
                importance_getter="cluster_centers_").fit(Z[:48], t[:48])
    parts["ap_ranking"] = _h(ap.ranking_)
    return _fit(parts)


# lane vdv-fin (2026-11-24): the lane fits six RFE wrappers on 96 rows and returns no estimator; its transform
# is of the fit's own rows, and RFE.transform keeps its batch part on x-prep-rfe.
_batch_decl("n/a:fit-probe (six RFE fits hashed on their own rows, no estimator held; RFE.predict and "
            "RFE.transform keep their batch parts on x-prep-rfe)", "x-prep-rfe-no-round")


@lane("x-prep-score-edges")
@floor(rows=(4097, "4097 rows keeps the f_classif / chi2 / f_regression reductions and the RFE discriminant Gram"
                  " over three XB = 2048 row blocks (x_prep/blocked.mojo:18) with every NaN / inf edge column "
                  "intact; cut from 20000 on 2026-11-05, lane/slow-verification-lanes"))
def _(ml, X, yc, yr, Xh=None):
    """The reference's NaN / +inf score edges (f_classif of a constant and of
    a within-class-constant feature, chi2 of an all-zero feature),
    f_regression / r_regression with force_finite on and off, and RFE with
    importance_getter as a dotted path."""
    # three XB = 2048 row blocks (x_prep/blocked.mojo:30), the last one ragged, so the
    # blocked partials and their ordered fold still run (2026-11-05, lane/slow-verification-lanes;
    # was the whole 20000-row fixture)
    rows = 4500
    Z, yc, yr = X[:rows], yc[:rows], yr[:rows]
    y3 = _prep_three_class(Z, yr)
    Xe = np.array(Z[:, :6], dtype=np.float32)
    Xe[:, 1] = 2.5
    Xe[:, 2] = y3.astype(np.float32)
    Xz = np.abs(Xe)
    Xz[:, 4] = 0
    Xr = Xe.copy()
    Xr[:, 3] = yr * 2
    parts = dict(fc=_h(*ml.f_classif(Xe, y3)), c2=_h(*ml.chi2(Xz, y3)),
                 kbest=_h(np.array(ml.SelectKBest(k=3).fit(Xe, y3).get_support())))
    for ff in (True, False):
        parts[f"fr{int(ff)}"] = _h(*ml.f_regression(Xr, yr, force_finite=ff))
        parts[f"rr{int(ff)}"] = _h(ml.r_regression(Xe, yr, force_finite=ff))
    # importance_getter: an attribute path (a callable getter is refused: user Python code)
    for j, g in enumerate(("coef_",)):
        m = ml.RFE(ml.LinearDiscriminantAnalysis(), n_features_to_select=5, step=3,
                   importance_getter=g).fit(Z, y3)
        parts[f"rfe{j}"] = _h(m.ranking_, m.transform(Z[:256]))
    return _fit(parts, m, lambda e: (e.predict(Xh[:256]), e.transform(Xh[:256])))


_batch_decl(_rows_calls("predict", "transform", sl=slice(0, 256)), "x-prep-score-edges")


@lane("x-prep-complement-nb")
def _(ml, X, yc, yr, Xh=None):
    y3 = _prep_three_class(X, yr)
    m = ml.ComplementNB(alpha=0.7).fit(_prep_abs(X), y3)
    mn = ml.ComplementNB(norm=True).fit(_prep_abs(X), yc)
    parts = dict(flp=_h(m.feature_log_prob_), norm=_h(mn.feature_log_prob_),
                 norm_proba=_h(mn.predict_proba(_prep_abs(X[:256]))))
    out = _prep_clf(m, _prep_abs(X), _prep_abs(Xh), ("feature_count_", "class_log_prior_"))
    out.update(parts)
    return out


_batch_decl(_rows_calls("predict", "predict_proba", sl=slice(0, 256), prep=_prep_abs), "x-prep-complement-nb")


def _prep_cat_codes(X):
    """Category indices 0..4 from the fixture (clip of |x| * 2)."""
    return np.clip(np.floor(np.abs(X) * 2), 0, 4).astype(np.float32)


@lane("x-prep-categorical-nb")
def _(ml, X, yc, yr, Xh=None):
    y3 = _prep_three_class(X, yr)
    Xc, Xhc = _prep_cat_codes(X), _prep_cat_codes(Xh)
    m = ml.CategoricalNB(alpha=0.5).fit(Xc, y3)
    parts = dict(flp=_h(*m.feature_log_prob_), ncat=_h(m.n_categories_))
    out = _prep_clf(m, Xc, Xhc, ("class_count_", "class_log_prior_"))
    out.update(parts)
    return out


_batch_decl(_rows_calls("predict", "predict_proba", sl=slice(0, 256), prep=_prep_cat_codes), "x-prep-categorical-nb")


@lane("x-prep-priors")
@floor(rows=(4097, "4097 rows keeps the GaussianNB / MultinomialNB class sums and the LDA / QDA Grams with "
                  "explicit priors over three XB = 2048 blocks (x_prep/gram_blocked.mojo:29, blocked for n > "
                  "XB); cut from 20000 on 2026-11-05, lane/slow-verification-lanes"))
def _(ml, X, yc, yr, Xh=None):
    # three XB = 2048 row blocks (x_prep/blocked.mojo:30), the last one ragged, so the
    # blocked partials and their ordered fold still run (2026-11-05, lane/slow-verification-lanes;
    # was the whole 20000-row fixture)
    rows = 4500
    Z, yc, yr = X[:rows], yc[:rows], yr[:rows]
    y3 = _prep_three_class(Z, yr)
    g = ml.GaussianNB(priors=[0.2, 0.5, 0.3]).fit(Z, y3)
    mn = ml.MultinomialNB(class_prior=[0.1, 0.6, 0.3]).fit(_prep_abs(Z), y3)
    lda = ml.LinearDiscriminantAnalysis(priors=[1.0, 2.0, 1.0]).fit(Z, y3)
    qda = ml.QuadraticDiscriminantAnalysis(priors=[0.25, 0.25, 0.5], reg_param=0.01).fit(Z, y3)
    parts = dict(g=_h(g.predict_proba(Z[:256])), mn=_h(mn.class_log_prior_, mn.predict_proba(_prep_abs(Z[:256]))),
                 lda=_h(lda.priors_, lda.coef_, lda.predict_proba(Z[:256])), qda=_h(qda.predict_proba(Z[:256])))
    return _fit(parts, lda, lambda e: (e.predict_proba(Xh[:256]),))


class _prep_PyCov:
    """A covariance_estimator written in plain Python floats (IEEE double, the
    same bits on every box): the population covariance of the rows it is
    fitted on plus a 0.125 ridge, so every class's block is positive definite."""

    def fit(self, X):
        rows = [[float(v) for v in r] for r in X.tolist()]
        n, d = len(rows), len(rows[0])
        mean = [sum(r[j] for r in rows) / n for j in range(d)]
        self.covariance_ = [[sum((r[a] - mean[a]) * (r[b] - mean[b]) for r in rows) / n + (0.125 if a == b else 0.0)
                             for b in range(d)] for a in range(d)]
        return self


class _prep_Splits:
    """A cv splitter object: three interleaved test folds, the rest training."""

    def split(self, X, y=None):
        n = len(y)
        for k in range(3):
            test = [i for i in range(n) if i % 3 == k]
            yield [i for i in range(n) if i % 3 != k], test


@lane("x-prep-user-objects")
def _(ml, X, yc, yr, Xh=None):
    """User objects the library accepts: TargetEncoder cv=<splitter> folds /
    cv=<(train, test) pairs> and
    categories=<list> (one training value left out, one unseen added).
    LinearDiscriminantAnalysis / QuadraticDiscriminantAnalysis refuse a
    covariance_estimator object at fit (no Python callback in the runtime,
    2026-10-24): the `refusals` part holds that each refuses with the
    documented TypeError, and the discriminant parts are the supported native
    configuration instead (LDA shrinkage, QDA reg_param). Revised 2026-10-24
    (lane verify-coverage-20261024): the old body fit LDA/QDA with a Python
    covariance estimator and read REFUSED on every fixture. Revised
    2026-10-25 (lane verify-lane-contracts-20261025): SimpleImputer refuses a
    callable strategy (ValueError, no Python callback in the runtime), so the
    `si` part is the built-in order statistic, strategy='median', with the
    same missing indicator."""
    Xm, Xhm = _prep_with_nan(X), _prep_with_nan(Xh)
    parts = {}
    si = ml.SimpleImputer(strategy="median", add_indicator=True).fit(Xm)
    parts["si"] = _h(si.statistics_, si.transform(Xm[:256]))
    y3 = _prep_three_class(X, yr)
    Xs, ys = X[:600], y3[:600]
    refused = []

    def _refuses(make):
        try:
            make().fit(Xs, ys)
        except TypeError as error:
            return int("cannot invoke Python callbacks" in str(error))
        return 0

    for s in ("lsqr", "eigen"):  # glue: the two covariance solvers
        refused.append(_refuses(lambda: ml.LinearDiscriminantAnalysis(solver=s, covariance_estimator=_prep_PyCov())))
        m = ml.LinearDiscriminantAnalysis(solver=s, shrinkage=0.25).fit(Xs, ys)
        parts["lda_" + s] = _h(m.covariance_, m.coef_, m.intercept_, m.predict_proba(X[:256]))
    refused.append(_refuses(lambda: ml.QuadraticDiscriminantAnalysis(solver="eigen", covariance_estimator=_prep_PyCov(),
                                                                     store_covariance=True)))
    q = ml.QuadraticDiscriminantAnalysis(reg_param=0.25, store_covariance=True).fit(Xs, ys)
    parts["qda"] = _h(*q.covariance_, q.predict_proba(X[:256]))
    parts["refusals"] = _h(np.asarray(refused, dtype=np.int64))
    Xq, Xhq = _prep_categorical(X), _prep_categorical(Xh)
    cats = []
    for j in range(Xq.shape[1]):
        num = [float(v) for v in np.unique(Xq[:, j])]
        cats.append(sorted(num[:1] + num[2:] + [float(np.float32(max(num) + 7.5))]))
    # the splitter's folds cross as (train, test) pairs: only mojolearn splitters run in the door
    t = ml.TargetEncoder(categories=cats, cv=list(_prep_Splits().split(Xq, yr)))
    parts["te_split"] = _h(t.fit_transform(Xq, yr), *t.encodings_)
    pairs = [(np.flatnonzero(np.arange(len(yc)) % 4 != k), np.flatnonzero(np.arange(len(yc)) % 4 == k))
             for k in range(4)]
    tb = ml.TargetEncoder(cv=pairs)
    parts["te_pairs"] = _h(tb.fit_transform(Xq, yc), tb.transform(Xq[:256]))
    return _fit(parts, t, lambda e: (e.transform(Xhq[:256]),))


_batch_decl(_rows_calls("transform", sl=slice(0, 256), prep=_prep_categorical), "x-prep-user-objects")


@lane("x-prep-label-binarizer-multilabel")
def _(ml, X, yc, yr, Xh=None):
    """LabelBinarizer on a multilabel indicator y: pos / neg labels, a
    pos_label=0 switch, and the thresholded inverse."""
    Y = (X[:, :4] > 0.3).astype(np.int64)
    Yh = (Xh[:, :4] > 0.3).astype(np.int64)
    m = ml.LabelBinarizer(neg_label=-1, pos_label=2).fit(Y)
    z = ml.LabelBinarizer(neg_label=-3, pos_label=0).fit(Y)
    parts = dict(classes=_h(m.classes_), t=_h(m.transform(Y[:256])), z=_h(z.transform(Y[:256])),
                 inv=_h(m.inverse_transform(X[:256, :4] * 3), m.inverse_transform(X[:256, :4], threshold=0.1)))
    return _fit(parts, m, lambda e: (e.transform(Yh[:256]),))


def _prep_most_common(col):
    """The most frequent non-NaN value of a column (the first on a tie)."""
    u, c = np.unique(col[~np.isnan(col)], return_counts=True)
    return float(u[int(np.argmax(c))])


@lane("x-prep-infrequent")
def _(ml, X, yc, yr, Xh=None):
    """OrdinalEncoder / OneHotEncoder min_frequency and max_categories (a
    NaN category in column 0), handle_unknown 'infrequent_if_exist' / 'warn'
    / 'ignore' / 'use_encoded_value', drop 'first' / 'if_binary' / a list,
    and the inverse transforms."""
    Xq, Xhq = _prep_categorical_nan(X), _prep_categorical_nan(Xh)
    Xhq[::5, 1] = np.float32(55)   # unseen
    parts = {}
    for j, kw in enumerate((dict(min_frequency=40), dict(max_categories=3), dict(min_frequency=0.07, max_categories=4))):
        o = ml.OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, **kw).fit(Xq)
        Z = o.transform(Xhq[:256])
        parts[f"ord{j}"] = _h(*[c for c in o.infrequent_categories_ if c is not None], Z, o.inverse_transform(Z))
    import warnings
    for j, kw in enumerate((dict(min_frequency=40, handle_unknown="infrequent_if_exist"),
                            dict(max_categories=3, handle_unknown="ignore", drop="first"),
                            dict(max_categories=2, handle_unknown="warn", drop="if_binary"),
                            dict(min_frequency=25, handle_unknown="infrequent_if_exist",
                                 drop=[_prep_most_common(Xq[:, c]) for c in range(Xq.shape[1])]))):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            e = ml.OneHotEncoder(**kw).fit(Xq)
            Z = e.transform(Xhq[:256])
        parts[f"ohe{j}"] = _h(Z, e.inverse_transform(e.transform(Xq[:256])))
    m = ml.OneHotEncoder(min_frequency=40, handle_unknown="infrequent_if_exist").fit(Xq)
    return _fit(parts, m, lambda e: (e.transform(Xhq[:256]),))


_batch_decl(_rows_calls("transform", sl=slice(0, 256), prep=_prep_categorical_nan), "x-prep-infrequent")


@lane("x-prep-nb-partial")
def _(ml, X, yc, yr, Xh=None):
    """partial_fit of every naive Bayes classifier over three uneven batches
    (the first lacking a class, the last weighted), and a partial_fit after fit."""
    y3 = _prep_three_class(X, yr)
    cuts = [(0, 300), (300, 1100), (1100, min(len(y3), 1900))]
    first = np.flatnonzero(y3[:300] != 2)
    w = (np.abs(X[:, 1]) + 0.5).astype(np.float32)
    parts = {}
    Xa, Xc = _prep_abs(X), _prep_cat_codes(X)
    Xc[:300] = np.minimum(Xc[:300], 2)   # the categories widen in later batches
    for nm, data in (("GaussianNB", X), ("MultinomialNB", Xa), ("ComplementNB", Xa), ("BernoulliNB", X),
                     ("CategoricalNB", Xc)):
        m = getattr(ml, nm)()
        m.partial_fit(data[first], y3[first], classes=[0, 1, 2])
        m.partial_fit(data[300:1100], y3[300:1100])
        a, b = cuts[2]
        m.partial_fit(data[a:b], y3[a:b], sample_weight=w[a:b])
        attrs = [m.class_count_, m.predict_proba(data[:256])]
        attrs += [m.theta_, m.var_] if nm == "GaussianNB" else \
            (list(m.category_count_) if nm == "CategoricalNB" else [m.feature_count_])
        parts[nm] = _h(*attrs)
    g = ml.GaussianNB().fit(X[:500], y3[:500]).partial_fit(X[500:900], y3[500:900])
    parts["after_fit"] = _h(g.theta_, g.var_, g.predict_proba(X[:256]))
    return _fit(parts, g, lambda e: (e.predict_proba(Xh[:256]),))


_batch_decl(_rows_calls("predict", "predict_proba", sl=slice(0, 256)), "x-prep-nb-partial")


@lane("x-prep-kbins-methods")
def _(ml, X, yc, yr, Xh=None):
    """KBinsDiscretizer quantile_method: every numpy method besides the two
    the x-prep-kbins lane runs, on a tie-heavy (quarter-rounded) fixture."""
    Xr = np.round(X[:2001] * 4).astype(np.float32) / np.float32(4)
    parts = {}
    for meth in ("inverted_cdf", "closest_observation", "interpolated_inverted_cdf", "hazen", "weibull",
                 "median_unbiased", "normal_unbiased"):
        m = ml.KBinsDiscretizer(n_bins=7, encode="ordinal", quantile_method=meth).fit(Xr)
        parts[meth] = _h(*m.bin_edges_, m.transform(X[:256]))
    m = ml.KBinsDiscretizer(n_bins=6, quantile_method="hazen").fit(X)
    return _fit(parts, m, lambda e: (e.transform(Xh[:256]),))


_batch_decl(_rows_calls("transform", sl=slice(0, 256)), "x-prep-kbins-methods")


def _prep_first_six(X):
    return np.array(X[:, :6], dtype=np.float32)


def _prep_first_four(X):
    return np.array(X[:, :4], dtype=np.float32)


def _prep_nan_first_six(X):
    return _prep_with_nan(X[:, :6])


@lane("x-prep-kbins-weights")
def _(ml, X, yc, yr, Xh=None):
    """KBinsDiscretizer sample_weight: the weighted percentile (averaged and
    not), the nonzero-weight range (uniform), the weighted Lloyd (kmeans),
    integer weights with zeros and real ones, and the weighted resample."""
    Xs = _prep_first_six(X[:2000])
    n = Xs.shape[0]
    wi = (np.arange(n) % 4).astype(np.float32)
    wr = ((np.arange(n) * 7919) % 13 / 3.0).astype(np.float32)
    parts = {}
    m = None
    for name, kw in (("q", dict()), ("qi", dict(quantile_method="inverted_cdf")), ("u", dict(strategy="uniform")),
                     ("k", dict(strategy="kmeans"))):
        for wn, w in (("int", wi), ("real", wr)):
            m = ml.KBinsDiscretizer(n_bins=5, encode="ordinal", **kw).fit(Xs, sample_weight=w)
            parts[f"{name}_{wn}"] = _h(*m.bin_edges_)
            parts[f"{name}_{wn}_t"] = _h(m.transform(Xs[:256]))
    ms = ml.KBinsDiscretizer(n_bins=4, encode="ordinal", subsample=500, random_state=2).fit(Xs, sample_weight=wi)
    parts["sub"] = _h(*ms.bin_edges_)
    return _fit(parts, m, lambda e: (e.transform(_prep_first_six(Xh[:256])),))


_batch_decl(_rows_calls("transform", sl=slice(0, 256), prep=_prep_first_six), "x-prep-kbins-weights")


@lane("x-prep-spline-options")
def _(ml, X, yc, yr, Xh=None):
    """SplineTransformer: an explicit knot array, 'linear' and 'periodic'
    extrapolation, sample_weight on uniform and quantile knots,
    handle_missing='zeros' and order='F'."""
    Xs = _prep_first_four(X[:2000])
    n = Xs.shape[0]
    kn = np.array([[-2.0] * 4, [-0.5] * 4, [0.3] * 4, [1.5] * 4])
    w = (np.arange(n) % 4).astype(np.float32)
    Xn = _prep_with_nan(Xs)
    parts = {}
    m = None
    for name, kw, fit_w, data in (
            ("kn", dict(knots=kn), None, Xs), ("lin3", dict(extrapolation="linear"), None, Xs),
            ("lin1", dict(extrapolation="linear", degree=1, knots=kn), None, Xs),
            ("per", dict(extrapolation="periodic"), None, Xs),
            ("perkn", dict(extrapolation="periodic", knots=kn, degree=2, include_bias=False), None, Xs),
            ("wu", dict(), w, Xs), ("wq", dict(knots="quantile", n_knots=6), w, Xs),
            ("nan", dict(handle_missing="zeros", knots="quantile"), None, Xn),
            ("f", dict(order="F", degree=2), None, Xs)):
        e = ml.SplineTransformer(**kw).fit(data, sample_weight=fit_w)
        parts[name] = _h(e.transform(data[:256]))
        if name == "lin3":
            m = e
    return _fit(parts, m, lambda e: (e.transform(_prep_first_four(Xh[:256])),))


_batch_decl(_rows_calls("transform", sl=slice(0, 256), prep=_prep_first_four), "x-prep-spline-options")


@lane("x-prep-iterative-options")
def _(ml, X, yc, yr, Xh=None):
    """IterativeImputer: the random order, n_nearest_features, sample_posterior
    (truncated), add_indicator, the reference's matrix inf-norm stop, and
    another (mojolearn) estimator: the rounds over its fit / predict."""
    Xm = _prep_nan_first_six(X[:1500])
    parts = {}
    m = ml.IterativeImputer(imputation_order="random", random_state=1, max_iter=6, add_indicator=True)
    parts["rand"] = _h(m.fit_transform(Xm), np.array([m.n_iter_]))
    e = ml.IterativeImputer(n_nearest_features=3, random_state=2, max_iter=3)
    parts["nnf"] = _h(e.fit_transform(Xm), np.array([e.n_iter_]))
    e = ml.IterativeImputer(sample_posterior=True, random_state=3, max_iter=2, min_value=-2.0, max_value=2.0)
    parts["post"] = _h(e.fit_transform(Xm), e.transform(_prep_nan_first_six(Xh[:256])))
    e = ml.IterativeImputer(max_iter=12, tol=1e-4)
    parts["stop"] = _h(e.fit_transform(Xm), np.array([e.n_iter_]))
    e = ml.IterativeImputer(estimator=ml.Ridge(alpha=2.0), max_iter=2)
    parts["est"] = _h(e.fit_transform(Xm))
    return _fit(parts, m, lambda e: (e.transform(_prep_nan_first_six(Xh[:256])),))


_batch_decl(_rows_calls("transform", sl=slice(0, 256), prep=_prep_nan_first_six), "x-prep-iterative-options")


def _prep_scaler_nan(X):
    """The first six columns, every 7th entry missing, and column 5 missing
    from row 256 on (a per-feature count; the batch rows see none of it)."""
    Xm = np.array(X[:, :6], dtype=np.float32)
    Xm.reshape(-1)[::7] = np.nan
    Xm[256:, 5] = np.nan
    return Xm


@lane("x-prep-scaler-options")
def _(ml, X, yc, yr, Xh=None):
    """StandardScaler / MinMaxScaler item 5: NaN in fit and transform,
    StandardScaler sample_weight (with zero weights), partial_fit of both
    over three uneven batches (weighted and NaN ones too), an exactly
    constant column, and copy=False into the caller's buffer."""
    Xs = np.array(X[:3000, :6], dtype=np.float32)
    Xs[:, 2] = np.float32(1.75)
    Xn = _prep_scaler_nan(Xs)
    n = Xs.shape[0]
    w = ((np.arange(n) * 7919) % 13 / 3.0).astype(np.float32)
    cuts = ((0, 400), (400, 1700), (1700, n))
    parts = {}
    for name, data, sw in (("nan", Xn, None), ("w", Xs, w), ("nan_w", Xn, w)):
        m = ml.StandardScaler().fit(data, sample_weight=sw)
        parts["std_" + name] = _h(m.mean_, m.var_, m.scale_, np.asarray(m.n_samples_seen_, dtype=np.float32),
                                  m.transform(Xn[:256]), m.inverse_transform(Xn[:256]))
    for name, data, sw in (("plain", Xs, None), ("nan", Xn, None), ("w", Xs, w)):
        m = ml.StandardScaler()
        for a, b in cuts:
            m.partial_fit(data[a:b], sample_weight=None if sw is None else sw[a:b])
        parts["std_partial_" + name] = _h(m.mean_, m.var_, m.scale_, np.asarray(m.n_samples_seen_, dtype=np.float32),
                                          m.transform(Xn[:256]))
    for rng_ in ((0, 1), (-3, 2)):
        m = ml.MinMaxScaler(feature_range=rng_, clip=True).fit(Xn)
        parts[f"mm_nan{rng_}"] = _h(m.data_min_, m.data_max_, m.scale_, m.min_, m.transform(Xn[:256]),
                                    m.inverse_transform(Xn[:256]))
    m = ml.MinMaxScaler()
    for a, b in cuts:
        m.partial_fit(Xn[a:b])
    parts["mm_partial"] = _h(m.data_min_, m.data_max_, m.scale_, m.min_, m.transform(Xn[:256]))
    buf = Xn[:256].copy()
    ml.StandardScaler(copy=False).fit(Xs, sample_weight=w).transform(buf)
    parts["copy_false"] = _h(buf)
    s = ml.StandardScaler().fit(Xn, sample_weight=w)
    return _fit(parts, s, lambda e: (e.transform(_prep_scaler_nan(Xh[:256])),))


_batch_decl(_rows_calls("transform", sl=slice(0, 256), prep=_prep_scaler_nan), "x-prep-scaler-options")


@lane("resample-bca")
def _(ml, X, yc, yr, Xh=None):
    """resample.bootstrap(method='BCa') (DEVIATION 1699, closed by the
    DEVIATION 5410 ndtri / ndtr seam): the three statistics with a jackknife
    arm, each alternative, on the bootstrap lane's first 2048 values of yr
    (a paired two-column sample for diff_means). The distribution, the
    interval and the two order positions at the adjusted levels are hashed."""
    rs = ml.resample
    x = np.ascontiguousarray(yr[:2048])
    two = np.ascontiguousarray(np.stack([yr[:2048], X[:2048, 3]], 1).astype(np.float32))
    parts = {}
    for name, data, stat, alt in (("mean", x, "mean", "two-sided"), ("mean-less", x, "mean", "less"),
                                  ("std", x, "std", "greater"), ("diff", two, "diff_means", "two-sided")):
        b = rs.bootstrap(data, statistic=stat, n_resamples=1024, method="BCa", random_state=5,
                         alternative=alt, confidence_level=0.9)
        parts[name] = _h(b.distribution, np.asarray([b.point_estimate, b.standard_error, b.confidence_interval[0],
                                                     b.confidence_interval[1]], dtype=np.float64),
                         np.asarray([b.order_low, b.order_high], dtype=np.int64))
    return _fit(parts)


@lane("resample-unpaired")
def _(ml, X, yc, yr, Xh=None):
    """resample.bootstrap((x, y), 'diff_means', paired=False): two samples
    of different lengths (yr's first 1500 and X[:, 3]'s first 1100) resampled
    independently, percentile / basic / BCa. The distribution, interval and
    order positions are hashed; sample 0's means are held to the one-sample
    mean bootstrap bit for bit (its map is that one's)."""
    rs = ml.resample
    x = np.ascontiguousarray(yr[:1500])
    y = np.ascontiguousarray(X[:1100, 3]).astype(np.float32)
    parts = {}
    for name, meth, alt in (("pct", "percentile", "two-sided"), ("basic", "basic", "less"), ("bca", "BCa", "two-sided")):
        b = rs.bootstrap((x, y), statistic="diff_means", paired=False, n_resamples=1024, method=meth,
                         random_state=9, alternative=alt)
        parts[name] = _h(b.distribution, np.asarray([b.point_estimate, b.standard_error, b.confidence_interval[0],
                                                     b.confidence_interval[1]], dtype=np.float64),
                         np.asarray([b.order_low, b.order_high], dtype=np.int64))
    return _fit(parts)


@lane("resample-perm-samples")
def _(ml, X, yc, yr, Xh=None):
    """resample.permutation_test(permutation_type='samples'): the paired
    diff_means null of (yr, X[:, 3]) over 1500 pairs and the one-sample
    sign-flip mean null of their differences, 2048 permutations, each
    alternative. Null, statistic, p-value and the two counts hashed."""
    rs = ml.resample
    a = np.ascontiguousarray(yr[:1500])
    b = np.ascontiguousarray(X[:1500, 3]).astype(np.float32)
    d = (a - b).astype(np.float32)
    parts = {}
    for alt in ("two-sided", "less", "greater"):
        p = rs.permutation_test(a, b, statistic="diff_means", permutation_type="samples", n_resamples=2048,
                                random_state=6, alternative=alt)
        q = rs.permutation_test(d, statistic="mean", permutation_type="samples", n_resamples=2048,
                                random_state=6, alternative=alt)
        for tag, r in (("pair", p), ("flip", q)):
            parts[tag + "-" + alt] = _h(r.null_distribution, np.asarray([r.statistic, r.pvalue], dtype=np.float64),
                                        np.asarray([r.count_less, r.count_greater], dtype=np.int64))
    return _fit(parts)


@lane("resample-utils")
def _(ml, X, yc, yr, Xh=None):
    """resample.resample / resample_indices (sklearn.utils.resample): with
    and without replacement, the default n_samples and a smaller one, over
    the fixture's rows; the indices and the gathered yr are hashed."""
    rs = ml.resample
    n = int(X.shape[0])
    parts = {}
    for name, rep, ns in (("rep", True, None), ("rep-half", True, n // 2), ("perm", False, None),
                          ("perm-third", False, n // 3)):
        idx = np.asarray(rs.resample_indices(n, ns, replace=rep, random_state=8), dtype=np.int32)
        parts[name] = _h(idx, np.asarray(rs.resample(yr, replace=rep, n_samples=ns, random_state=8), dtype=np.float32))
    return _fit(parts)

# Prepare categorical inputs ONCE before slicing; row-local construction for
# multilabel inputs is deferred until each query because the list is ragged.
def _prep_batch_label_encoder(ml, e, Xh):
    labels = _prep_labels(Xh)
    known = labels[np.isin(labels, np.asarray(e.classes_))][:256]
    return [_BatchRows("transform known labels", known, lambda r: (e.transform(r),))]


_batch_decl(_prep_batch_label_encoder, "x-prep-label-encoder", revision="expansion-batch-2026-09-28-v1")
_batch_decl(_rows_calls("transform", prep=_prep_labels, sl=slice(0, 256)), "x-prep-label-binarizer", revision="expansion-batch-2026-09-28-v1")
_batch_decl(_rows_calls("transform", prep=lambda X: (X[:256, :4] > 0.3).astype(np.int64)),
            "x-prep-label-binarizer-multilabel", revision="expansion-batch-2026-09-28-v1")


def _prep_batch_multilabel(ml, e, Xh):
    return [_BatchRows("transform multilabel rows", Xh[:256],
                       lambda r: (e.transform(_prep_multilabel(r)),))]


_batch_decl(_prep_batch_multilabel, "x-prep-multilabel-binarizer", revision="expansion-batch-2026-09-28-v1")
_batch_decl(_rows_calls("transform", sl=slice(0, 256)), "x-prep-mutual-info", revision="expansion-batch-2026-09-28-v1")
_batch_decl(_rows_calls("transform", sl=np.s_[:256, :6]), "x-prep-mi-discrete", revision="expansion-batch-2026-09-28-v1")
_batch_decl(_rows_calls("predict_proba", sl=slice(0, 256)), "x-prep-priors", revision="expansion-batch-2026-09-28-v1")


def _prep_batch_bootstrap_variant(paired):
    def spec(ml, e, Xh):
        _, target = labels_for(Xh, HELDOUT_SEED)
        # Small property fixture: the training fixture and its hashes do not
        # change. Counter-addressed replicate ranges need only 64 observations.
        x = np.ascontiguousarray(target[:64], dtype=np.float32)
        y = np.ascontiguousarray(Xh[:48 if not paired else 64, 3], dtype=np.float32)
        arms = (("mean", x, "mean"), ("std", x, "std"),
                ("diff", np.column_stack((x, y)), "diff_means")) if paired else (
                ("unpaired", (x, y), "diff_means"),)
        # BCa endpoints reduce over the complete replicate distribution and
        # legitimately refuse tiny windows (infinite bias correction). The
        # distribution itself uses the same counter-addressed samples for every
        # interval method: compare full BCa output to percentile slice output.
        return [_range_rows("BCa distribution vs percentile replicate slices " + name, BATCH_RANGE_ROWS,
                 lambda first, count, data=data, statistic=stat: (np.asarray(ml.resample.bootstrap(
                     data, statistic=statistic, paired=paired,
                     method="BCa" if first == 0 and count == BATCH_RANGE_ROWS else "percentile",
                     n_resamples=count,
                     r_first=first, random_state=5).distribution),),
                 min_batch=2, refusal=BOOTSTRAP_ONE_REFUSAL) for name, data, stat in arms]
    return spec


_batch_decl(_prep_batch_bootstrap_variant(True), "resample-bca", revision="bca-distribution-batch-2026-09-28-v2")
_batch_decl(_prep_batch_bootstrap_variant(False), "resample-unpaired", revision="bca-distribution-batch-2026-09-28-v2")


def _prep_batch_permutation_samples(ml, e, Xh):
    _, target = labels_for(Xh, HELDOUT_SEED)
    x = np.ascontiguousarray(target[:64], dtype=np.float32)
    y = np.ascontiguousarray(Xh[:64, 3], dtype=np.float32)
    def run(first, count, sign_flip):
        result = (ml.resample.permutation_test(x-y, statistic="mean", permutation_type="samples",
                    n_resamples=count, r_first=first, random_state=6) if sign_flip else
                  ml.resample.permutation_test(x, y, statistic="diff_means", permutation_type="samples",
                    n_resamples=count, r_first=first, random_state=6))
        return (np.asarray(result.null_distribution),)
    return [_range_rows("paired permutation " + label, BATCH_RANGE_ROWS,
                        lambda first, count, flip=flip: run(first, count, flip))
            for label, flip in (("pair", False), ("sign flip", True))]


_batch_decl(_prep_batch_permutation_samples, "resample-perm-samples", revision="expansion-batch-2026-09-28-v1")


def _prep_batch_resample_utils(ml, e, Xh):
    _, target = labels_for(Xh, HELDOUT_SEED)
    values = np.ascontiguousarray(target[:64], dtype=np.float32)
    return [_BatchPrefix("resample prefix replace=" + str(replace), 64,
                lambda count, replace=replace: (
                    np.asarray(ml.resample.resample_indices(64, count, replace=replace, random_state=8)),
                    np.asarray(ml.resample.resample(values, n_samples=count, replace=replace, random_state=8))), 0)
            for replace in (True, False)]


_batch_decl(_prep_batch_resample_utils, "resample-utils", revision="expansion-batch-2026-09-28-v1")


# ---------------------------------------------------------------- count-data transformers
# Lane sc-prep-1 (2026-11-28; RECORD OWED: the lanes have no reference yet, the next release records them). Each
# lane hashes a dense and a CSR run. The CSR input is `_prep_csr_matrix`, a plain object exposing the CSR form
# (format, shape, indptr, indices, data): the transformers read those buffers, so no SciPy is needed; a CSR
# result is built back as this class.


class _prep_csr_matrix:
    """The CSR form of a dense float32 block, in row order, zeros dropped (the fixture's own sparse input)."""
    format = "csr"

    def __init__(self, arg, shape=None):
        if isinstance(arg, tuple):
            data, indices, indptr = arg
            self.data, self.indices, self.indptr = np.asarray(data), np.asarray(indices), np.asarray(indptr)
            self.shape = tuple(shape)
            return
        A = np.ascontiguousarray(arg, dtype=np.float32)
        nz = A != 0
        self.indptr = np.concatenate([[0], np.cumsum(nz.sum(axis=1))]).astype(np.int32)
        self.indices = np.nonzero(nz)[1].astype(np.int32)
        self.data = A[nz].astype(np.float32)
        self.shape = A.shape


def _prep_counts(X, rows=600, cols=24):
    """Counts with many zeros from the fixture: floor(|x| * 3) where |x| > 0.6, else 0; column 5 of row 0 made
    dominant (a row a single column dominates, the highly-expressed rule's case). The (rows, cols) block is the
    fixture's values in row-major order re-cut to that shape (byte moves, no arithmetic), as `_decomp_eigh_wide`
    cuts its wide inputs (lane verify-strength-1, 2026-11-28): the fixture is 16 columns wide (17 on `odd`), so
    `X[:rows, :cols]` handed every lane here 16 genes whatever `cols` asked for; the highly-variable lane's 40
    genes were 16, one a bin of its 20 mean bins, which leaves the binned dispersion normalization nothing to
    normalize."""
    flat = np.ascontiguousarray(X, dtype=np.float32).reshape(-1)
    if rows * cols > flat.size:
        raise ValueError(f"count fixture: {rows}x{cols} needs {rows * cols} values, the fixture has {flat.size}")
    A = np.abs(flat[:rows * cols].reshape(rows, cols)).astype(np.float32)
    C = np.where(A > 0.6, np.floor(A * 3.0), 0.0).astype(np.float32)
    C[0, 5] = 500.0
    return C


def _prep_log1p(C):
    """log1p of the counts as float32, computed in float64 and rounded once (lane verify-strength-1, 2026-11-28):
    NumPy's float32 log1p is a per-platform SIMD or libm routine that is not correctly rounded, so two boxes could
    hand a lane inputs one ulp apart and the columns would differ for a reason that is not the product. The
    float64 result rounds to the same float32 on every box (the other fixtures take their tanh the same way)."""
    return np.ascontiguousarray(np.log1p(np.asarray(C, dtype=np.float64)).astype(np.float32))


def _prep_csr_h(R):
    return _h(np.asarray(R.data), np.asarray(R.indices), np.asarray(R.indptr))


@lane("x-prep-total-count-normalizer")
def _(ml, X, yc, yr, Xh=None):
    C = _prep_counts(X)
    S = _prep_csr_matrix(C)
    m = ml.TotalCountNormalizer().fit(C)
    t = ml.TotalCountNormalizer(target_sum=1e4).fit(C)
    # max_fraction 0.25, not Scanpy's 0.05: 0.05 is sized for thousands of genes; on these 24 a gene's average
    # share of a row is 1/24, so 0.05 left out every column in some row and the fit refused (every row total
    # zero). 0.25 leaves out the dominant column 5 of row 0 and the few others a short row lets pass it.
    rule = ml.TotalCountNormalizer(exclude_highly_expressed=True, max_fraction=0.25).fit(C)
    # the rule's columns given explicitly: the same totals, the same bits
    keep = np.asarray(rule.excluded_) == 0
    explicit = ml.TotalCountNormalizer(columns=keep).fit(C)
    idx = ml.TotalCountNormalizer(columns=np.nonzero(keep)[0]).fit(C)
    rs = ml.TotalCountNormalizer(exclude_highly_expressed=True, max_fraction=0.25).fit(S)
    parts = dict(median=_h(np.float32(m.target_sum_)), out=_h(m.transform(C[:256])), out_t=_h(t.transform(C[:256])),
                 excl=_h(rule.excluded_), out_rule=_h(rule.transform(C[:256])),
                 same_mask=_h(np.float32(np.array_equal(explicit.transform(C), rule.transform(C)))),
                 same_idx=_h(np.float32(np.array_equal(idx.transform(C), rule.transform(C)))),
                 csr=_prep_csr_h(rs.transform(S)), csr_excl=_h(rs.excluded_))
    # fit_transform is its own public endpoint: one call on the first 256 rows (their own median target)
    parts["fit_transform"] = _h(ml.TotalCountNormalizer().fit_transform(C[:256]))
    return _fit(parts, m, lambda e: (e.transform(_prep_counts(Xh)[:256]),))


@lane("x-prep-log1p-transformer")
def _(ml, X, yc, yr, Xh=None):
    C = _prep_counts(X)
    S = _prep_csr_matrix(C)
    m = ml.Log1pTransformer().fit(C)
    b = ml.Log1pTransformer(base=2).fit(S)
    parts = dict(out=_h(m.transform(C[:256])), csr2=_prep_csr_h(b.transform(S)))
    parts["fit_transform"] = _h(ml.Log1pTransformer(base=10).fit_transform(C[:256]))  # its own public endpoint
    return _fit(parts, m, lambda e: (e.transform(_prep_counts(Xh)[:256]),))


def _prep_intensities(X):
    """Signed cytometry-like intensities: the fixture's values times 256 (a power of two: an exact scaling, no
    rounding), so negatives, values near zero and values in the logarithmic range all occur (lane sc-cyto-1)."""
    return np.ascontiguousarray(np.asarray(X, dtype=np.float32) * np.float32(256.0))


@lane("x-prep-arcsinh-transformer")
def _(ml, X, yc, yr, Xh=None):
    # lane sc-cyto-1 (2026-11-29): asinh(x / cofactor) and its inverse, dense (cofactor 5, CyTOF) and CSR counts
    # (cofactor 150, flow); the inverse of the forward result is hashed too (the round trip's own words)
    V = _prep_intensities(X)
    C = _prep_counts(X)
    S = _prep_csr_matrix(C)
    m = ml.ArcsinhTransformer().fit(V)
    f = ml.ArcsinhTransformer(cofactor=150.0).fit(S)
    Y = m.transform(V[:256])
    parts = dict(out=_h(Y), back=_h(m.inverse_transform(Y)), csr=_prep_csr_h(f.transform(S)),
                 csr_back=_prep_csr_h(f.inverse_transform(f.transform(S))))
    return _fit(parts, m, lambda e: (e.transform(_prep_intensities(Xh)[:256]),))


@lane("x-prep-clipped-standard-scaler")
def _(ml, X, yc, yr, Xh=None):
    C = _prep_log1p(_prep_counts(X))
    S = _prep_csr_matrix(C)
    m = ml.ClippedStandardScaler(max_value=2.5).fit(C)
    u = ml.ClippedStandardScaler(zero_center=False, max_value=3.0).fit(S)
    parts = dict(mean=_h(m.mean_), std=_h(m.std_), out=_h(m.transform(C[:256])), csr=_prep_csr_h(u.transform(S)),
                 csr_std=_h(u.std_))
    # fit_transform is its own public endpoint: the statistics of the first 256 rows, then the clip
    parts["fit_transform"] = _h(ml.ClippedStandardScaler(max_value=2.0).fit_transform(C[:256]))
    return _fit(parts, m, lambda e: (e.transform(_prep_log1p(_prep_counts(Xh))[:256]),))


@lane("x-prep-highly-variable-genes")
def _(ml, X, yc, yr, Xh=None):
    C = _prep_counts(X, rows=600, cols=40)
    L = _prep_log1p(C)
    batches = (np.arange(C.shape[0]) % 3).astype(np.int64)
    parts = {}
    s = ml.HighlyVariableGenes(flavor="seurat").fit(L)
    parts["seurat"] = _h(s.highly_variable_, s.means_, s.dispersions_, s.dispersions_norm_)
    s8 = ml.HighlyVariableGenes(flavor="seurat", n_top_genes=8).fit(_prep_csr_matrix(L), batches)
    parts["seurat_top_batch"] = _h(s8.highly_variable_, s8.highly_variable_nbatches_, s8.dispersions_norm_)
    c = ml.HighlyVariableGenes(flavor="cell_ranger", n_top_genes=10).fit(L)
    parts["cell_ranger"] = _h(c.highly_variable_, c.dispersions_norm_)
    v = ml.HighlyVariableGenes(flavor="seurat_v3", n_top_genes=12).fit(C)
    parts["v3"] = _h(v.highly_variable_, v.variances_norm_, v.highly_variable_rank_)
    vb = ml.HighlyVariableGenes(flavor="seurat_v3", n_top_genes=12, span=0.5).fit(_prep_csr_matrix(C), batches)
    parts["v3_batch"] = _h(vb.highly_variable_, vb.variances_norm_, vb.highly_variable_nbatches_)
    parts["transform"] = _h(v.transform(C[:256]))
    parts["transform_csr"] = _prep_csr_h(s8.transform(_prep_csr_matrix(L[:256])))
    # fit_transform is its own public endpoint: the selection and the column subset in one call
    parts["fit_transform"] = _h(ml.HighlyVariableGenes(flavor="seurat", n_top_genes=6).fit_transform(L))
    return _fit(parts, v, lambda e: (e.transform(_prep_counts(Xh, rows=600, cols=40)[:256]),))


@lane("x-prep-regress-out")
def _(ml, X, yc, yr, Xh=None):
    C = _prep_log1p(_prep_counts(X))
    # lane verify-strength-1, 2026-11-28: the second covariate is fixture column 3. It was `X[:, 30]`, a column the
    # 16-wide fixture does not have: the lane raised IndexError on every fixture and side before it reached
    # RegressOut, so no cell of it (and neither of its fault arms) could ever move.
    cov = np.column_stack([C.sum(axis=1), X[:C.shape[0], 3]]).astype(np.float32)
    m = ml.RegressOut()
    R = m.fit_transform(C, cov)
    Rs = ml.RegressOut().fit_transform(_prep_csr_matrix(C), cov)
    parts = dict(res=_h(R), coef=_h(m.coef_), mean=_h(m.mean_), res_csr=_h(Rs), again=_h(m.transform(C[:256], cov[:256])))
    return _fit(parts, m)


# Lane sc-scrublet-1 (2026-11-28; RECORD OWED). The doublet detector on 300 cells x 40 genes: the count fixture
# with three cell types (a type's rows get +6 on its own 12 genes, integer adds), so doublets of two types sit
# apart from both and the simulated scores are two groups. One dense fit with an explicit threshold reaches every
# stage but the automatic threshold; its CSR twin must give the same words (`same_csr`); a CSR fit with the log,
# another ratio and a gene mask; a dense fit with the automatic threshold. Lane sc-scrublet-2: on a GPU column
# every fit here is ONE device call (x_prep/scrublet_device.mojo DB_OP_FIT), so these cells also cover the PCA
# table's PCA_OP_FIT_DEVICE_X and the neighbors table's NB_OP_SEARCH_DEVICE (their only callers); the CPU column
# keeps the host-word calls, and the two columns must give the same words.


def _prep_scrublet_counts(X):
    C = _prep_counts(X, rows=300, cols=40)
    types = np.arange(C.shape[0]) % 3
    for t in range(3):  # three fixture cell types
        C[types == t, 12 * t:12 * (t + 1)] += np.float32(6.0)
    return C


@lane("x-prep-scrublet")
def _(ml, X, yc, yr, Xh=None):
    C = _prep_scrublet_counts(X)
    S = _prep_csr_matrix(C)
    a = ml.Scrublet(n_prin_comps=8, threshold=0.25).fit(C)
    b = ml.Scrublet(n_prin_comps=8, threshold=0.25).fit(S)
    mask = np.zeros(C.shape[1], dtype=bool)
    mask[:36] = True
    lg = ml.Scrublet(n_prin_comps=6, threshold=0.25, log_transform=True, sim_doublet_ratio=1.5,
                     gene_mask=mask, random_state=7).fit(S)
    parts = dict(scores=_h(a.doublet_scores_, a.doublet_errors_), sim=_h(a.doublet_scores_sim_, a.doublet_errors_sim_),
                 parents=_h(a.doublet_parents_), calls=_h(a.predicted_doublets_, a.z_scores_),
                 rates=_h(np.float32(a.detected_doublet_rate_), np.float32(a.detectable_doublet_fraction_)),
                 same_csr=_h(np.float32(np.array_equal(np.asarray(a.doublet_scores_), np.asarray(b.doublet_scores_))
                                        and np.array_equal(np.asarray(a.doublet_scores_sim_),
                                                           np.asarray(b.doublet_scores_sim_)))),
                 csr_log=_h(lg.doublet_scores_, lg.doublet_scores_sim_, lg.doublet_parents_),
                 fit_predict=_h(ml.Scrublet(n_prin_comps=8, threshold=0.25).fit_predict(C)))
    try:
        auto = ml.Scrublet(n_prin_comps=8).fit(C)
        parts["auto"] = _h(np.float32(auto.threshold_), auto.predicted_doublets_)
    except RuntimeError as error:
        # the automatic rule's own refusal is an outcome too (the same on every column); any other error is not
        if "two modes" not in str(error):
            raise
        parts["auto"] = _h(np.float32(-1.0))
    return _fit(parts, a)


_batch_decl("n/a:fit only (a cell's score needs every cell's neighbours; there is no row-wise method)",
            "x-prep-scrublet")


_batch_decl(_rows_calls("transform", sl=slice(0, 256), prep=lambda Xh: _prep_counts(Xh)),
            "x-prep-total-count-normalizer", "x-prep-log1p-transformer")
_batch_decl(_rows_calls("transform", sl=slice(0, 256), prep=lambda Xh: _prep_intensities(Xh)),
            "x-prep-arcsinh-transformer")
_batch_decl(_rows_calls("transform", sl=slice(0, 256), prep=lambda Xh: _prep_log1p(_prep_counts(Xh))),
            "x-prep-clipped-standard-scaler")
_batch_decl(_rows_calls("transform", sl=slice(0, 256), prep=lambda Xh: _prep_counts(Xh, rows=600, cols=40)),
            "x-prep-highly-variable-genes")
_batch_decl("n/a:covariate rows (transform takes each row's covariates beside it; the lane hashes the "
            "fit_transform residuals and a transform of the first 256 rows with theirs)", "x-prep-regress-out")
