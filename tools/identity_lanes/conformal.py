# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# THE CONFORMAL FAMILY'S LANES (release family `conformal`; lane nf-conformal, 2026-12-01).
#
# tools/identity_break.py executes this file in its own namespace with the other fragments (id order: this file
# loads BEFORE `functions`), so the helpers of `functions` (`_functions_d`, `_functions_resident`) are read only
# inside the lane bodies, at call time, never at load. Every lane here loads the conformal binding
# (`_mojolearn_x_conformal_host`); the estimator lanes also load the linear family (the wrapped LinearRegression and
# LogisticRegression; bindings/lane_tests/conformal.json declares both). Conformal prediction runs on the host cores
# of every installation in float64: every lane is one-sided, missing its GPU side (`_one_sided`). Fixtures are
# light: generated from the hashed stream, rounded in float64 with elementwise IEEE operations only (no sum, no
# transcendental, no BLAS), so every box gets the same input words.

#: A conformal function reduces the whole calibration set it is given: a row subset is another call.
_CONFORMAL_BATCH_NA = ("n/a:function (a conformal function ranks the whole conformalization set it is given; a "
                       "row subset is another call, so there is no row-wise batch proposition)")


def _conformal_regression_fixture(n, tag):
    """n rows: targets on a grid of thousandths in [0, 10), predictions within about one unit of them (many tied
    absolute residuals), positive scales in [0.5, 1.5). IEEE elementwise operations only."""
    y = np.round(_hw((n,), tag + ":y", 0.0, 10.0).astype(np.float64), 3)
    noise = np.round(_hw((n,), tag + ":e", -1.0, 1.0).astype(np.float64), 2)
    yhat = np.round(y + noise, 3)
    sigma = np.round(_hw((n,), tag + ":s", 0.5, 1.5).astype(np.float64), 3)
    return y, yhat, sigma


def _conformal_proba_fixture(n, tag):
    """n rows of four class probabilities: three on a grid of thousandths in [0, 0.25), the fourth one minus the
    others (subtracted in a fixed order; the dyadic-free values make ties rare, the grid makes some), and a true
    class per row from the hashed stream."""
    a = np.round(_hw((n,), tag + ":a", 0.0, 0.25).astype(np.float64), 3)
    b = np.round(_hw((n,), tag + ":b", 0.0, 0.25).astype(np.float64), 3)
    c = np.round(_hw((n,), tag + ":c", 0.0, 0.25).astype(np.float64), 3)
    d = ((1.0 - a) - b) - c
    proba = np.ascontiguousarray(np.stack([a, b, c, d], axis=1))
    y = np.floor(_hw((n,), tag + ":y", 0.0, 4.0).astype(np.float64)).clip(0.0, 3.0)
    return proba, y


@lane("fn-conformal-split-regression")
def _(ml, X, yc, yr, Xh=None):
    """mojolearn.conformal.split_conformal_interval and the regression metrics (lane nf-conformal, 2026-12-01;
    RECORD OWED): 400 conformalization rows and 100 test rows of `_conformal_regression_fixture`; the absolute and
    the normalized score at three levels, the clipped and the infinite end of a level the rows cannot certify;
    coverage and mean width of each."""
    rows = 400
    y, yhat, sigma = _conformal_regression_fixture(rows + 100, "fn-conformal-split-regression")
    yc_, hc, sc = y[:rows], yhat[:rows], sigma[:rows]
    yt, ht, st = y[rows:], yhat[rows:], sigma[rows:]
    cf = ml.conformal
    levels = [0.8, 0.9, 0.95]

    def run(p):
        absolute = cf.split_conformal_interval(ht, yc_, hc, confidence_level=levels)
        normalized = cf.split_conformal_interval(ht, yc_, hc, confidence_level=levels,
                                                 conformity_score="residual_normalized", sigma=st,
                                                 sigma_conformalize=sc)
        clipped = cf.split_conformal_interval(ht, yc_, hc, confidence_level=0.999)
        infinite = cf.split_conformal_interval(ht, yc_, hc, confidence_level=0.999, allow_infinite_bounds=True)
        return dict(absolute=_functions_d(absolute), normalized=_functions_d(normalized),
                    clipped=_functions_d(clipped), infinite=_functions_d(infinite),
                    coverage=_functions_d(cf.regression_coverage_score(yt, absolute),
                                          cf.regression_coverage_score(yt, normalized)),
                    width=_functions_d(cf.regression_mean_width_score(absolute),
                                       cf.regression_mean_width_score(normalized)))

    return _functions_resident(ml, "split_conformal_interval", run, form="scalar")


@lane("fn-conformal-split-classification")
def _(ml, X, yc, yr, Xh=None):
    """mojolearn.conformal.split_conformal_set and the classification metrics (lane nf-conformal, 2026-12-01;
    RECORD OWED): 300 conformalization rows and 100 test rows of four classes (`_conformal_proba_fixture`); LAC at
    two levels, APS with each last-label rule (the randomized one under a fixed seed), RAPS with a given and an
    estimated k_reg; coverage and mean set size of each."""
    proba, y = _conformal_proba_fixture(400, "fn-conformal-split-classification")
    pc, ycal, pt, yt = proba[:300], y[:300], proba[300:], y[300:]
    cf = ml.conformal
    levels = [0.8, 0.9]

    def parts(sets):
        return _functions_d(sets, cf.classification_coverage_score(yt, sets), cf.classification_mean_width_score(sets))

    def run(p):
        return dict(
            lac=parts(cf.split_conformal_set(pt, ycal, pc, confidence_level=levels)),
            aps=parts(cf.split_conformal_set(pt, ycal, pc, confidence_level=levels, conformity_score="aps")),
            aps_false=parts(cf.split_conformal_set(pt, ycal, pc, confidence_level=levels, conformity_score="aps",
                                                   include_last_label=False)),
            aps_random=parts(cf.split_conformal_set(pt, ycal, pc, confidence_level=levels, conformity_score="aps",
                                                    include_last_label="randomized", random_state=11)),
            raps=parts(cf.split_conformal_set(pt, ycal, pc, confidence_level=levels, conformity_score="raps",
                                              k_reg=1, lambda_reg=0.05)),
            raps_star=parts(cf.split_conformal_set(pt, ycal, pc, confidence_level=levels, conformity_score="raps",
                                                   lambda_reg=0.05)))

    return _functions_resident(ml, "split_conformal_set", run, form="scalar")


@lane("fn-conformal-cross")
def _(ml, X, yc, yr, Xh=None):
    """mojolearn.conformal.conformal_folds and cross_conformal_interval (lane nf-conformal, 2026-12-01; RECORD OWED):
    the folds of 300 rows under two seeds and leave-one-out; 300 training rows of `_conformal_regression_fixture`
    with five fold models' predictions of 80 test rows (each fold model's prediction is the test target shifted by
    a fold-specific rounded offset, IEEE elementwise); CV+, minmax and base at three levels, and the infinite ends of
    a level the rows cannot certify."""
    y, yhat, _s = _conformal_regression_fixture(380, "fn-conformal-cross")
    cf = ml.conformal
    folds = cf.conformal_folds(300, 5, random_state=17)
    fw = np.asarray(folds)
    offsets = np.round(_hw((5,), "fn-conformal-cross:o", -0.5, 0.5).astype(np.float64), 2)
    mu = np.ascontiguousarray(np.round(yhat[300:][None, :] + offsets[:, None], 3))
    levels = [0.8, 0.9, 0.95]

    def run(p):
        return dict(
            folds=_functions_d(folds, cf.conformal_folds(300, 5, random_state=18), cf.conformal_folds(12, -1)),
            plus=_functions_d(cf.cross_conformal_interval(y[:300], yhat[:300], fw, mu, confidence_level=levels)),
            minmax=_functions_d(cf.cross_conformal_interval(y[:300], yhat[:300], fw, mu, confidence_level=levels,
                                                            method="minmax")),
            base=_functions_d(cf.cross_conformal_interval(y[:300], yhat[:300], fw, mu, y_pred=yhat[300:],
                                                          confidence_level=levels, method="base")),
            infinite=_functions_d(cf.cross_conformal_interval(y[:300], yhat[:300], fw, mu, confidence_level=0.999,
                                                              allow_infinite_bounds=True)))

    return _functions_resident(ml, "cross_conformal_interval", run, form="scalar")


@lane("fn-conformal-cqr")
def _(ml, X, yc, yr, Xh=None):
    """mojolearn.conformal.conformalized_quantile_interval (lane nf-conformal, 2026-12-01; RECORD OWED): 300
    conformalization rows and 100 test rows of `_conformal_regression_fixture`, with a lower and an upper band
    around the prediction (offsets from the hashed stream, rounded: some rows inside, some outside the band);
    the symmetric and the per-tail correction, and the infinite ends of a level the rows cannot certify."""
    y, yhat, sigma = _conformal_regression_fixture(400, "fn-conformal-cqr")
    lo = np.round(yhat - 0.6 * sigma, 3)
    hi = np.round(yhat + 0.6 * sigma, 3)
    cf = ml.conformal

    def run(p):
        return dict(
            symmetric=_functions_d(cf.conformalized_quantile_interval(lo[300:], hi[300:], y[:300], lo[:300],
                                                                      hi[:300], confidence_level=0.9,
                                                                      symmetric_correction=True)),
            tails=_functions_d(cf.conformalized_quantile_interval(lo[300:], hi[300:], y[:300], lo[:300], hi[:300],
                                                                  confidence_level=0.9)),
            infinite=_functions_d(cf.conformalized_quantile_interval(lo[300:], hi[300:], y[:300], lo[:300],
                                                                     hi[:300], confidence_level=0.999,
                                                                     allow_infinite_bounds=True)))

    return _functions_resident(ml, "conformalized_quantile_interval", run, form="scalar")


@lane("fn-conformal-aci")
def _(ml, X, yc, yr, Xh=None):
    """mojolearn.conformal.adaptive_conformal_interval (lane nf-conformal, 2026-12-01; RECORD OWED): a 300-step
    series whose residual scale doubles at step 150 (IEEE elementwise); every earlier step and a 40-step window,
    gamma 0.02 and 0 (the fixed level), and a large gamma that drives the level past 1 (empty intervals)."""
    steps = 300
    y, yhat, _s = _conformal_regression_fixture(steps, "fn-conformal-aci")
    scale = np.where(np.arange(steps) < 150, 1.0, 2.0)
    ys = np.round(yhat + (y - yhat) * scale, 3)
    cf = ml.conformal

    def run(p):
        return dict(
            all=_functions_d(cf.adaptive_conformal_interval(ys, yhat, confidence_level=0.9, gamma=0.02)),
            window=_functions_d(cf.adaptive_conformal_interval(ys, yhat, confidence_level=0.9, gamma=0.02,
                                                               window=40)),
            fixed=_functions_d(cf.adaptive_conformal_interval(ys, yhat, confidence_level=0.9, gamma=0.0)),
            wild=_functions_d(cf.adaptive_conformal_interval(ys, yhat, confidence_level=0.8, gamma=0.9, window=10)))

    return _functions_resident(ml, "adaptive_conformal_interval", run, form="scalar")


@lane("fn-conformal-split-estimators")
def _(ml, X, yc, yr, Xh=None):
    """mojolearn.conformal.SplitConformalRegressor and SplitConformalClassifier over LinearRegression and
    LogisticRegression (lane nf-conformal, 2026-12-01; RECORD OWED): 120 training, 60 conformalization and 20 test
    rows of three features; each wrapper fitted (prefit=False) through the native estimator entry, conformalized and
    queried; CrossConformalRegressor with three shuffled folds (CV+, the mean and the median aggregate);
    ConformalizedQuantileRegressor over QuantileRegressor (its three levels set natively, 200 ADMM iterations at
    most); the parts digest the scores, the folds, the intervals and the sets."""
    n = 200
    Xf = np.round(_hw((n, 3), "fn-conformal-split-estimators:x", -1.0, 1.0).astype(np.float64), 3)
    yreg = np.round((Xf[:, 0] * 2.0 - Xf[:, 1]) + _hw((n,), "fn-conformal-split-estimators:e", -0.2, 0.2), 3)
    ycls = (Xf[:, 0] + Xf[:, 2] > 0.0).astype(np.float64)
    tr, ca, te = slice(0, 120), slice(120, 180), slice(180, 200)
    cf = ml.conformal

    def run(p):
        scr = cf.SplitConformalRegressor(ml.LinearRegression(), confidence_level=[0.8, 0.9], prefit=False)
        scr.fit(Xf[tr], yreg[tr]).conformalize(Xf[ca], yreg[ca])
        reg_pred, reg_iv = scr.predict_interval(Xf[te])
        scc = cf.SplitConformalClassifier(ml.LogisticRegression(), confidence_level=0.8, prefit=False,
                                          conformity_score="aps")
        scc.fit(Xf[tr], ycls[tr]).conformalize(Xf[ca], ycls[ca])
        cls_pred, cls_sets = scc.predict_set(Xf[te])
        ccr = cf.CrossConformalRegressor(ml.LinearRegression(), confidence_level=0.8, cv=3, random_state=5)
        ccr.fit_conformalize(Xf[:180], yreg[:180])
        ccr_pred, ccr_iv = ccr.predict_interval(Xf[te])
        ccr_med = ccr.predict(Xf[te], aggregate_predictions="median")
        cqr = cf.ConformalizedQuantileRegressor(ml.QuantileRegressor(alpha=0.0, max_iter=200), confidence_level=0.8)
        cqr.fit(Xf[tr], yreg[tr]).conformalize(Xf[ca], yreg[ca])
        cqr_pred, cqr_iv = cqr.predict_interval(Xf[te])
        # cov-nf-c (2026-12-01): every wrapper's predict too, and each wrapper's digest_ and training_digest_ (as
        # UTF-8 bytes, read after the answer calls: a read-only call that moved the state moves the lane)
        def dg(m):
            return (np.frombuffer(m.digest_.encode("utf-8"), dtype=np.uint8),
                    np.frombuffer(m.training_digest_.encode("utf-8"), dtype=np.uint8))

        return dict(regressor=_functions_d(scr.conformity_scores_, reg_pred, reg_iv, scr.predict(Xf[te]), *dg(scr)),
                    quantile=_functions_d(cqr.conformity_scores_, cqr_pred, cqr_iv, cqr.predict(Xf[te]), *dg(cqr)),
                    classifier=_functions_d(scc.conformity_scores_, cls_pred, cls_sets, scc.predict(Xf[te]),
                                            *dg(scc)),
                    cross=_functions_d(ccr.folds_, ccr.conformity_scores_, ccr_pred, ccr_iv, ccr_med, *dg(ccr)))

    return _functions_resident(ml, "SplitConformalRegressor", run, form="scalar")


_one_sided("fn-conformal-split-regression", missing="gpu",
           reason="split_conformal_interval runs on the host cores in float64 (a sort of the scores); device='gpu' "
                  "is refused by name")
_one_sided("fn-conformal-split-classification", missing="gpu",
           reason="split_conformal_set runs on the host cores in float64; device='gpu' is refused by name")
_one_sided("fn-conformal-cross", missing="gpu",
           reason="conformal_folds and cross_conformal_interval run on the host cores in float64; device='gpu' is "
                  "refused by name")
_one_sided("fn-conformal-cqr", missing="gpu",
           reason="conformalized_quantile_interval runs on the host cores in float64; device='gpu' is refused by name")
_one_sided("fn-conformal-aci", missing="gpu",
           reason="adaptive_conformal_interval is sequential by nature (each step's level reads the previous step's "
                  "miss) and runs on the host in float64; device='gpu' is refused by name")
_one_sided("fn-conformal-split-estimators", missing="gpu",
           reason="the conformal wrappers' own step runs on the host cores; device='gpu' is refused by name")
_batch_decl(_CONFORMAL_BATCH_NA, "fn-conformal-split-regression", "fn-conformal-split-classification",
            "fn-conformal-cross", "fn-conformal-cqr", "fn-conformal-aci", "fn-conformal-split-estimators")
