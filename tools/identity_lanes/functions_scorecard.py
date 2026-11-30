# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# THE SCORECARD AND INFERENCE FUNCTIONS' LANES (lane scorecard-1, 2026-11-29; RECORD OWED: the next release's one
# verification records them). Loaded after `functions` (id order), whose `_functions_*` helpers they call.
# Each lane is light (a few hundred rows of the fixture, a handful of features) and reaches each code path of its
# table operation once: x_prep/scorecard.mojo through x_prep/scorecard_table.mojo, on the GPU image and its CPU
# column. Every part is a digest of the function's answer; the two sides must give the same words.


def _scorecard_x(X, n, d, tag):
    """n x d float32 features from the fixture, values rounded to sixteenths so prebins and pooled KS values tie."""
    F = _functions_mat(X, n, d, tag)
    return np.ascontiguousarray((np.round(F * np.float32(16.0)) / np.float32(16.0)).astype(np.float32))


def _scorecard_binning_parts(bn):
    return _functions_d(bn["n_bins"], bn["n_prebins"], bn["count"], bn["event"], bn["event_rate"], bn["woe"],
                        bn["iv"], bn["js"], bn["total_iv"], bn["total_js"], *bn["splits"], *bn["categories"],
                        *bn["category_bins"])


@lane("fn-woe-binning")
def _(ml, X, yc, yr, Xh=None):
    """mojolearn.woe_binning / woe_transform / select_features_by_iv on 800 rows x 4 features: three numerical
    (one with NaN as the missing bin, one with a special code) and one categorical (eight codes, cat_cutoff sends the
    rarest to the others bin); the default CART prebins with the "auto" trend (the four trend recurrences), the
    quantile prebins with an ascending trend, a bin-count bound and a bin-size bound, the uniform prebins with a peak
    and a minimum event-rate difference; the transform as WoE, as indices and as event rates with an empirical
    missing value; the IV selection."""
    F = _scorecard_x(X, 800, 4, "fn-woe:x")
    F[:, 3] = np.floor((np.tanh(F[:, 3]) + np.float32(1.0)) * np.float32(4.0)).astype(np.float32)
    F[::37, 1] = np.float32(np.nan)
    F[::53, 2] = np.float32(-9.0)
    y = _functions_classes(X, 800, 2, "fn-woe:y")
    kinds = ["numerical", "numerical", "numerical", "categorical"]

    def run(p):
        auto = ml.woe_binning(p(F), p(y), dtype=kinds, special_codes=[-9.0], cat_cutoff=0.03)
        asc = ml.woe_binning(p(F[:, :3]), p(y), prebinning_method="quantile", monotonic_trend="ascending",
                             max_n_bins=5, min_bin_size=0.05)
        peak = ml.woe_binning(p(F[:, :3]), p(y), prebinning_method="uniform", max_n_prebins=12,
                              monotonic_trend="peak", min_event_rate_diff=0.01)
        return dict(auto=_scorecard_binning_parts(auto), asc=_scorecard_binning_parts(asc),
                    peak=_scorecard_binning_parts(peak),
                    woe=_functions_d(ml.woe_transform(p(F), auto)),
                    indices=_functions_d(ml.woe_transform(p(F), auto, metric="indices")),
                    event_rate=_functions_d(ml.woe_transform(p(F), auto, metric="event_rate",
                                                             metric_missing="empirical")))

    return _functions_resident(ml, "woe_binning", run, form="scalar")


@lane("fn-select-features-by-iv")
def _(ml, X, yc, yr, Xh=None):
    """mojolearn.select_features_by_iv (lane devices-gaps-a, 2026-11-29: moved out of fn-woe-binning when the
    selection became host-only by decision): the IV selection of a 600 x 4 binning with no bounds, with a minimum
    and a maximum IV, and the top two. One-sided: the selection reads a fitted binning's totals on the host."""
    F = _scorecard_x(X, 600, 4, "fn-select-iv:x")
    y = _functions_classes(X, 600, 2, "fn-select-iv:y")
    b = ml.woe_binning(F, y)
    # The answer is a fit record (`_fit`), as every lane returns: a bare dict reached the
    # harness's probe (`fit.probe`) and failed there (lane smoke-fix-attrs).
    return _fit(dict(all=_functions_d(ml.select_features_by_iv(b, min_iv=0.0)),
                     bounded=_functions_d(ml.select_features_by_iv(b, min_iv=0.01, max_iv=5.0)),
                     top=_functions_d(ml.select_features_by_iv(b, min_iv=0.0, top=2))))


@lane("fn-scorecard-points")
def _(ml, X, yc, yr, Xh=None):
    """mojolearn.scorecard_points / scorecard_score on a 600 x 3 binning: pdo_odds scaling with rounding, min_max
    scaling with intercept-based and reversed points, no scaling; the scores of the same rows."""
    F = _scorecard_x(X, 600, 3, "fn-card:x")
    y = _functions_classes(X, 600, 2, "fn-card:y")
    coef = np.asarray([-0.75, -0.5, -0.25], dtype=np.float32)

    def run(p):
        bn = ml.woe_binning(p(F), p(y), max_n_bins=6)
        pdo = ml.scorecard_points(bn, coef, -0.125, scaling_method="pdo_odds",
                                  scaling_method_params={"pdo": 20, "odds": 50, "scorecard_points": 600},
                                  rounding=True)
        mm = ml.scorecard_points(bn, coef, -0.125, scaling_method="min_max",
                                 scaling_method_params={"min": 300, "max": 850}, intercept_based=True,
                                 reverse_scorecard=True)
        raw = ml.scorecard_points(bn, coef, -0.125)
        return dict(pdo=_functions_d(pdo["points"], np.float32(pdo["factor"]), np.float32(pdo["offset"])),
                    mm=_functions_d(mm["points"], np.float32(mm["intercept_points"]), np.float32(mm["min_log_odds"]),
                                    np.float32(mm["max_log_odds"])),
                    raw=_functions_d(raw["points"]),
                    score_pdo=_functions_d(ml.scorecard_score(p(F), bn, pdo)),
                    score_mm=_functions_d(ml.scorecard_score(p(F), bn, mm)))

    return _functions_resident(ml, "scorecard_points", run, form="scalar")


@lane("fn-stability-index")
def _(ml, X, yc, yr, Xh=None):
    """mojolearn.population_stability_index / characteristic_stability_index: 900 expected and 700 actual rows of
    3 shifted and scaled columns, NaN in the actual sample (the missing row); quantile, uniform and given bins; an
    empty bin takes eps."""
    E = _scorecard_x(X, 900, 3, "fn-psi:e")
    A = np.ascontiguousarray((_scorecard_x(X, 700, 3, "fn-psi:a") * np.float32(1.25) + np.float32(0.125)))
    A[::41, 0] = np.float32(np.nan)

    def run(p):
        q = ml.population_stability_index(p(E[:, 0].copy()), p(A[:, 0].copy()))
        u = ml.population_stability_index(p(E[:, 1].copy()), p(A[:, 1].copy()), bins=6, strategy="uniform")
        g = ml.population_stability_index(p(E[:, 2].copy()), p(A[:, 2].copy()),
                                          bins=np.asarray([-0.5, 0.0, 0.5, 4.0], dtype=np.float32), eps=1e-3)
        c = ml.characteristic_stability_index(p(E), p(A), bins=8)

        def psi(r):
            return _functions_d(np.float32(r["psi"]), r["edges"], r["expected_count"], r["actual_count"],
                                r["expected_pct"], r["actual_pct"], r["contribution"])

        return dict(quantile=psi(q), uniform=psi(u), given=psi(g),
                    csi=_functions_d(c["csi"], c["n_bins"], *c["edges"], c["expected_count"], c["actual_count"],
                                     c["contribution"]))

    return _functions_resident(ml, "population_stability_index", run, form="scalar")


@lane("fn-ks-2samp")
def _(ml, X, yc, yr, Xh=None):
    """mojolearn.ks_2samp / scorecard_ks: 300 and 200 rows of 2 columns with tied values; exact two-sided, less and
    greater p-values, the asymptotic forms, a 2-D call (one test per column), NaN propagated; the scorecard KS of a
    score against a binary target."""
    a = _scorecard_x(X, 300, 2, "fn-ks:a")
    b = np.ascontiguousarray(_scorecard_x(X, 200, 2, "fn-ks:b") * np.float32(1.5) + np.float32(0.0625))
    bn = b[:, 1].copy()
    bn[7] = np.float32(np.nan)
    y = _functions_classes(X, 300, 2, "fn-ks:y")
    s = np.ascontiguousarray(a[:, 0] + np.float32(0.25) * y.astype(np.float32))

    def ks(r):
        return _functions_d(np.float32(r.statistic), np.float32(r.pvalue), np.float32(r.statistic_location),
                            np.int32(r.statistic_sign))

    def run(p):
        a0, b0 = p(a[:, 0].copy()), p(b[:, 0].copy())
        two = ml.ks_2samp(a0, b0)
        less = ml.ks_2samp(a0, b0, alternative="less", method="exact")
        greater = ml.ks_2samp(a0, b0, alternative="greater", method="exact")
        asym = ml.ks_2samp(a0, b0, method="asymp")
        asym_g = ml.ks_2samp(a0, b0, alternative="greater", method="asymp")
        cols = ml.ks_2samp(p(a), p(b))
        nan = ml.ks_2samp(a0, p(bn))
        card = ml.scorecard_ks(p(y), p(s))
        return dict(two=ks(two), less=ks(less), greater=ks(greater), asymp=ks(asym), asymp_greater=ks(asym_g),
                    columns=_functions_d(cols.statistic, cols.pvalue, cols.statistic_location,
                                         cols.statistic_sign),
                    nan=_functions_d(np.float32(np.isnan(nan.statistic))),
                    card=_functions_d(np.float32(card["statistic"]), np.float32(card["pvalue"]),
                                      np.float32(card["threshold"]), np.int32(card["n_event"])))

    return _functions_resident(ml, "ks_2samp", run, form="scalar")


@lane("fn-logistic-inference")
def _(ml, X, yc, yr, Xh=None):
    """mojolearn.logistic_inference on 600 rows x 3 features: an unpenalized fit (nonrobust, HC0, HC1, another
    alpha), an L2 fit with C = 0.5 (the penalized information), a fit without intercept."""
    F = _functions_mat(X, 600, 3, "fn-logit:x")
    y = _functions_classes(X, 600, 2, "fn-logit:y")

    def inf(r):
        return _functions_d(r.params, r.bse, r.tvalues, r.pvalues, r.conf_int(), r.cov_params(),
                            np.float32([r.llf, r.llnull, r.llr, r.llr_pvalue, r.prsquared, r.aic,
                                        r.bic]))

    def run(p):
        plain = ml.LogisticRegression(penalty=None).fit(F, y)
        l2 = ml.LogisticRegression(C=0.5).fit(F, y)
        nocept = ml.LogisticRegression(penalty=None, fit_intercept=False).fit(F, y)
        return dict(nonrobust=inf(ml.logistic_inference(plain, p(F), p(y))),
                    hc0=inf(ml.logistic_inference(plain, p(F), p(y), cov_type="HC0")),
                    hc1=inf(ml.logistic_inference(plain, p(F), p(y), cov_type="HC1", alpha=0.1)),
                    l2=inf(ml.logistic_inference(l2, p(F), p(y))),
                    nocept=inf(ml.logistic_inference(nocept, p(F), p(y))))

    return _functions_resident(ml, "logistic_inference", run, form="scalar")


_batch_decl(_FUNCTIONS_BATCH_NA, "fn-woe-binning", "fn-scorecard-points", "fn-stability-index", "fn-ks-2samp",
            "fn-logistic-inference")
# lane devices-gaps-a (2026-11-29): host-only by decision (bindings/prep_scorecard_native_door.mojo `_select_by_iv`)
_one_sided("fn-select-features-by-iv", missing="gpu",
           reason="select_features_by_iv reads a fitted binning's d IV totals on the host (no data, no program); device='gpu' is refused by name")
_batch_decl(_FUNCTIONS_BATCH_NA, "fn-select-features-by-iv")
