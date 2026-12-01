# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# THE CAUSAL FAMILY'S LANES (release family `causal`; lane nf-causal, 2026-12-01; RECORD OWED).
#
# tools/identity_break.py executes this file in the harness namespace in id order, BEFORE `functions`: nothing here
# reads a `_functions_*` name at load time (the lane bodies call `_functions_d` and `_functions_resident` at run time,
# when every fragment is loaded). Every lane loads the causal host binding `_mojolearn_x_causal_host` and nothing of
# another family. The family runs on the host cores of every installation: every lane is one-sided, missing its GPU
# side (`_one_sided`). Fixtures are light, seeded and generated from the hashed stream (`_hw`), rounded in float64,
# built from IEEE adds, multiplies, divides and comparisons only, so every box gets the same input words.

_CAUSAL_BATCH_NA = ("n/a:function (a causal estimate is a function of the whole sample it is given; a row subset "
                    "is another estimate, so there is no row-wise batch proposition)")


def _causal_fixture(n, d, tag):
    """n rows of d covariates in thousandths on [-1, 1); a treatment whose probability rises with the first
    covariate, 0.5 + 0.35 x0 / (1 + |x0|), drawn by comparison with a uniform; an outcome
    0.5 x0 + 0.8 x1 + 1.5 T + 0.25 x0 T + noise, rounded to thousandths in float64."""
    X = np.round(_hw((n, d), tag + ":x", -1.0, 1.0).astype(np.float64), 3)
    u = _hw((n,), tag + ":u", 0.0, 1.0).astype(np.float64)
    x0 = X[:, 0]
    s = 0.5 + 0.35 * x0 / (1.0 + np.abs(x0))
    t = (u < s).astype(np.float64)
    noise = _hw((n,), tag + ":e", -0.5, 0.5).astype(np.float64)
    y = np.round(0.5 * x0 + 0.8 * X[:, 1] + 1.5 * t + 0.25 * (x0 * t) + noise, 3)
    return np.ascontiguousarray(X.astype(np.float32)), t, y


def _causal_dg(*models):
    """The `digest_` of each fitted object, and its `training_digest_` (lane cov-nf-c, 2026-12-01): each hex string
    as its UTF-8 bytes. Read after the answer calls, so a read-only call that moved the state moves the lane."""
    out = []
    for m in models:  # glue: the part's few fitted objects
        out.append(np.frombuffer(m.digest_.encode("utf-8"), dtype=np.uint8))
        out.append(np.frombuffer(m.training_digest_.encode("utf-8"), dtype=np.uint8))
    return out


@lane("fn-causal-ipw")
def _(ml, X, yc, yr, Xh=None):
    """mojolearn.LogisticRegressionPropensityModel, compute_propensity_score, trim_propensity, overlap_diagnostics
    and IPWEstimator (lane nf-causal, 2026-12-01; RECORD OWED): 300 rows of 3 covariates of `_causal_fixture`; the
    propensity fit and its scores on held-out rows; Crump and bounds trimming; the overlap diagnostics with the
    standardized differences; the ATE (Hajek, Horvitz-Thompson with Crump trimming) and the ATT (stabilized, bounds
    trimming, a C = 10 propensity model) and an estimate from given scores. Each part digests the estimate, standard
    error, interval, p-value, scores, weights and kept rows."""
    Xc, t, y = _causal_fixture(300, 3, "fn-causal-ipw")

    def parts(e):
        return _functions_d(float(e.effect_), float(e.stderr_), e.conf_int_, float(e.pvalue_), e.propensity_,
                            e.weights_, e.kept_, int(e.n_kept_), e.trim_bounds_, int(e.n_iter_), *_causal_dg(e))

    def prop():
        model = ml.LogisticRegressionPropensityModel(C=10.0)
        held = model.fit(Xc[:200], t[:200]).predict(Xc[200:])
        p, fitted = ml.compute_propensity_score(Xc, t, X_pred=Xc[:50])
        # nf-integrate-1 (2026-12-01): fit_predict on the same rows too (every public method reached)
        again = ml.LogisticRegressionPropensityModel(C=10.0).fit_predict(Xc[:200], t[:200])
        return _functions_d(model.coef_, float(model.intercept_), int(model.n_iter_), held, p, fitted.coef_, again,
                            *_causal_dg(model, fitted))

    def overlap():
        p, _m = ml.compute_propensity_score(Xc, t)
        r = ml.overlap_diagnostics(Xc, t, p)
        keep, band = ml.trim_propensity(p, method="crump")
        keep_b, band_b = ml.trim_propensity(p, method="bounds", bounds=(0.3, 0.7))
        # cov-nf-c (2026-12-01): scores spread over [0.01, 0.99), where max 1 / (e (1 - e)) exceeds twice its mean,
        # so the Crump band is searched and applied (the fitted scores of this fixture need no trimming)
        wide = np.round(_hw((200,), "fn-causal-ipw:wide", 0.01, 0.99).astype(np.float64), 3)
        keep_w, band_w = ml.trim_propensity(wide, method="crump")
        return _functions_d(r.propensity_min, r.propensity_max, r.propensity_mean, r.common_support,
                            int(r.n_outside_support), r.effective_sample_size, r.smd_unweighted, r.smd_weighted,
                            keep, band, keep_b, band_b, keep_w, band_w,
                            np.frombuffer(r.digest_.encode("utf-8"), dtype=np.uint8))

    given = np.round(np.clip(0.5 + 0.3 * Xc[:, 0].astype(np.float64), 0.05, 0.95), 3)
    return _functions_resident(ml, "IPWEstimator", lambda p: dict(
        prop=prop(),
        overlap=overlap(),
        ate_hajek=parts(ml.IPWEstimator().fit(Xc, t, y)),
        # nf-integrate-1 (2026-12-01): estimate_ate and conf_int at another level (every public method reached)
        estimate=_functions_d(*ml.IPWEstimator().estimate_ate(Xc, t, y),
                              *ml.IPWEstimator().fit(Xc, t, y).conf_int(alpha=0.1)),
        ate_ht=parts(ml.IPWEstimator(weighting="horvitz_thompson", trim="crump").fit(Xc, t, y)),
        att_stab=parts(ml.IPWEstimator(estimand="att", weighting="stabilized", trim=(0.05, 0.95),
                                       propensity_model=ml.LogisticRegressionPropensityModel(C=10.0)).fit(Xc, t, y)),
        given=parts(ml.IPWEstimator(estimand="att").fit(None, t, y, p=given))), form="scalar")


@lane("fn-causal-dr")
def _(ml, X, yc, yr, Xh=None):
    """mojolearn.DRLearner (lane nf-causal, 2026-12-01; RECORD OWED): 240 rows of 3 covariates of `_causal_fixture`;
    two folds on X; three folds with X = the first covariate and W = the other two, a C = 10 propensity model and
    random_state 5; W only (a constant effect). Each part digests the ATE and ATT with their errors and intervals,
    the out-of-fold nuisances, the pseudo-outcome, the folds and the final model with its effects and mean."""
    Xc, t, y = _causal_fixture(240, 3, "fn-causal-dr")

    def parts(m, Xq):
        return _functions_d(float(m.ate_), float(m.ate_stderr_), float(m.ate_pvalue_), float(m.att_),
                            float(m.att_stderr_), m.ate_interval(), m.att_interval(alpha=0.1), m.propensity_, m.mu0_,
                            m.mu1_, m.pseudo_outcome_, m.folds_, m.coef_, float(m.intercept_), m.effect(Xq),
                            float(m.ate(Xq)), *_causal_dg(m))

    def constant():
        m = ml.DRLearner(random_state=3).fit(y, t, W=Xc)
        return _functions_d(float(m.ate_), float(m.ate_stderr_), float(m.att_), m.pseudo_outcome_, m.folds_,
                            m.effect(), float(m.ate()), *_causal_dg(m))

    return _functions_resident(ml, "DRLearner", lambda p: dict(
        x=parts(ml.DRLearner().fit(y, t, X=Xc), Xc[:40]),
        xw=parts(ml.DRLearner(cv=3, random_state=5,
                              model_propensity=ml.LogisticRegressionPropensityModel(C=10.0)).fit(
            y, t, X=np.ascontiguousarray(Xc[:, :1]), W=np.ascontiguousarray(Xc[:, 1:])),
            np.ascontiguousarray(Xc[:40, :1])),
        w=constant()), form="scalar")


@lane("fn-causal-match")
def _(ml, X, yc, yr, Xh=None):
    """mojolearn.NearestNeighborMatch (lane nf-causal, 2026-12-01; RECORD OWED): 300 rows of `_causal_fixture`
    matched on a score in thousandths (ties on purpose); greedy without replacement in the shuffled order (the
    default, and random_state 9), with replacement at ratio 2, no caliper in row order. Each part digests the pairs,
    the matched count, the caliper and the effect on the treated."""
    Xc, t, y = _causal_fixture(300, 2, "fn-causal-match")
    score = np.round(0.5 + 0.3 * Xc[:, 0].astype(np.float64) / (1.0 + np.abs(Xc[:, 0].astype(np.float64))), 3)

    def parts(m):
        pairs = m.match(score, t)
        att = m.estimate_att(y, score, t)
        return _functions_d(pairs, att, int(m.n_matched_), float(m.caliper_), m.treated_index_, m.control_index_,
                            m.att_interval(), *_causal_dg(m))

    return _functions_resident(ml, "NearestNeighborMatch", lambda p: dict(
        greedy=parts(ml.NearestNeighborMatch()),
        seeded=parts(ml.NearestNeighborMatch(caliper=0.05, random_state=9)),
        replace=parts(ml.NearestNeighborMatch(replace=True, ratio=2)),
        plain=parts(ml.NearestNeighborMatch(caliper=None, shuffle=False))), form="scalar")


@lane("fn-causal-uplift")
def _(ml, X, yc, yr, Xh=None):
    """mojolearn.SLearner, TLearner and XLearner and the uplift curves and scores (lane nf-causal, 2026-12-01;
    RECORD OWED): 240 rows of 3 covariates of `_causal_fixture`; each learner's coefficient words, effects and mean
    effect on 40 held-out rows (the X-learner with a C = 10 propensity model); the uplift and Qini curves of the
    T-learner's effect rounded to hundredths (ties on purpose) against a binary outcome, the perfect curves and the
    two scores (Qini with and without a negative effect)."""
    Xc, t, y = _causal_fixture(240, 3, "fn-causal-uplift")
    Xq = np.ascontiguousarray(Xc[:40])

    def parts(m):
        m.fit(y, t, X=Xc)
        # nf-integrate-1 (2026-12-01): predict (causalml's name for effect) too
        return _functions_d(m.models_coef_, m.effect(Xq), float(m.ate(Xq)), m.predict(Xq), *_causal_dg(m))

    def curves():
        u = np.round(np.asarray(ml.TLearner().fit(y, t, X=Xc).effect(Xc)), 2)
        yb = (y > np.median(y)).astype(np.float64)
        return _functions_d(ml.uplift_curve(yb, u, t), ml.qini_curve(yb, u, t), ml.perfect_uplift_curve(yb, t),
                            ml.perfect_qini_curve(yb, t), ml.perfect_qini_curve(yb, t, negative_effect=False),
                            float(ml.uplift_auc_score(yb, u, t)), float(ml.qini_auc_score(yb, u, t)),
                            float(ml.qini_auc_score(yb, u, t, negative_effect=False)))

    return _functions_resident(ml, "XLearner", lambda p: dict(
        s=parts(ml.SLearner()),
        t=parts(ml.TLearner()),
        x=parts(ml.XLearner(propensity_model=ml.LogisticRegressionPropensityModel(C=10.0))),
        curves=curves()), form="scalar")


_one_sided("fn-causal-ipw", missing="gpu",
           reason="the propensity model, trimming, overlap diagnostics and IPW run on the host cores (float64 "
                  "estimates around the CPU LogisticRegression fit); device='gpu' is refused by name")
_one_sided("fn-causal-dr", missing="gpu",
           reason="DRLearner runs on the host cores (cross-fitted CPU LogisticRegression and LinearRegression fits, "
                  "float64 estimates); device='gpu' is refused by name")
_one_sided("fn-causal-match", missing="gpu",
           reason="NearestNeighborMatch runs on the host cores (greedy matching without replacement is sequential "
                  "by nature; with replacement the treated rows are split across the cores); device='gpu' is "
                  "refused by name")
_one_sided("fn-causal-uplift", missing="gpu",
           reason="the S-, T- and X-learner (CPU LinearRegression and LogisticRegression fits) and the uplift curves "
                  "(a sort and prefix sums) run on the host cores; device='gpu' is refused by name")
_batch_decl(_CAUSAL_BATCH_NA, "fn-causal-ipw", "fn-causal-dr", "fn-causal-match", "fn-causal-uplift")
