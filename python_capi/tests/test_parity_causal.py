# SPDX-License-Identifier: Apache-2.0
"""The causal family at the Python boundary: what the old package's bindings/mojolearn/tests/test_causal_dr.py,
test_causal_ipw.py, test_causal_match.py, test_causal_uplift.py and test_causal_digest.py (last at e8b04101e1^)
checked there and no current file did (audit parity-tests E, chunk 1): the constructors' defaults (get_params), the
attributes and objects returned (dtypes, shapes, tuples), the refusals in words, and a fitted digest that a read-only
call leaves where it was. The numerics are the native checks src/causal/checks/{ipw,dr,match,uplift}_check.mojo and
src/checks/native_tests/causal_member_check.mojo; the C smoke src/capi/tests/smoke_causal.h; the expected values below
are the hand-worked literals the old tests asserted (no reference library, no NumPy math for an expected value).
PARALLEL PLAN: every test is independent (`pytest -n <cores>`)."""
import math

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402

causal = ml.causal

# ---- the fixtures of the old tests

Y4 = [1.0, 2.0, 3.0, 5.0]
T4 = [0, 1, 0, 1]
HALF = [0.5, 0.5, 0.5, 0.5]

# the exact linear model of causal/checks/dr_check.mojo: x_i = ((3 i) mod 7) / 8 - 3/8, T_i = i mod 2
N = 40
XV_LIST = [((3 * i) % 7) / 8 - 0.375 for i in range(N)]
XV = np.array(XV_LIST)
TV = np.array([i % 2 for i in range(N)])
YV = np.array([1.0 + 2.0 * x + (0.5 + x) * (i % 2) for i, x in enumerate(XV_LIST)])
X40 = XV.reshape(-1, 1).astype(np.float32)
# by hand: sum of (3 i) mod 7 over i < 40 is 5 * 21 + (0 + 3 + 6 + 2 + 5) = 121, so mean x = 121 / 320 - 3/8 = 1/320;
# over the odd rows 2 * 21 + (3 + 2 + 1 + 0 + 6 + 5) = 59, so mean x | T = 1 is 59 / 160 - 3/8 = -1/160
MEAN_X = 1.0 / 320.0
MEAN_X_TREATED = -1.0 / 160.0

S7 = [0.25, 0.5, 0.75, 0.625, 0.5, 0.5, 1.0]
T7 = [0, 1, 0, 1, 0, 0, 1]
Y7 = [0.0, 3.0, 1.0, 4.0, 2.0, 2.0, 5.0]

YU = [1, 0, 1, 0]
UU = [0.9, 0.5, 0.3, 0.1]
TU = [1, 1, 0, 0]

X8 = np.array([[0.0, 1.0], [1.0, 0.5], [2.0, -0.5], [3.0, 0.0], [0.5, 1.5], [2.5, -1.0], [1.5, 0.25], [3.5, 0.75]],
              dtype=np.float32)
T8 = np.array([0, 0, 1, 1, 0, 1, 0, 1])
Y8 = np.array([1.0, 1.5, 3.0, 4.5, 0.5, 4.0, 2.0, 5.5])


def _hex(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


# ---- IPWEstimator, LogisticRegressionPropensityModel, trimming, overlap (old test_causal_ipw.py)


def test_ipw_defaults():
    p = causal.IPWEstimator().get_params(deep=False)
    assert p["estimand"] == "ate" and p["weighting"] == "hajek" and p["propensity_model"] is None
    assert tuple(p["clip_bounds"]) == (1e-3, 0.999) and p["trim"] is None and p["alpha"] == 0.05
    assert p["device"] is None
    m = causal.LogisticRegressionPropensityModel().get_params(deep=False)
    assert m["C"] == 1.0 and m["penalty"] == "l2" and m["max_iter"] == 1000 and m["fit_intercept"] is True


def test_ipw_given_scores_objects():
    est = causal.IPWEstimator().fit(None, T4, Y4, p=HALF)
    assert est.effect_ == 1.5 and est.mu1_ == 3.5 and est.mu0_ == 2.0
    assert est.stderr_ == pytest.approx(math.sqrt(26.0) / 4.0, rel=1e-14)
    lo, hi = est.conf_int_
    assert lo < 1.5 < hi
    assert est.conf_int(0.05) == pytest.approx(tuple(est.conf_int_), rel=1e-14)
    assert np.asarray(est.weights_).dtype == np.float64 and np.asarray(est.kept_).dtype == np.uint8
    assert est.n_kept_ == 4 and est.n_iter_ == 0
    ht = causal.IPWEstimator(weighting="horvitz_thompson").fit(None, T4, Y4, p=HALF)
    assert ht.effect_ == 1.5 and ht.stderr_ == pytest.approx(math.sqrt(147.0) / 4.0, rel=1e-14)
    att = causal.IPWEstimator(estimand="att", weighting="horvitz_thompson").fit(None, T4, Y4, p=HALF)
    assert att.effect_ == 1.5 and att.stderr_ == pytest.approx(math.sqrt(90.0) / 4.0, rel=1e-14)
    ate, lb, ub = causal.IPWEstimator().estimate_ate(None, T4, Y4, p=HALF)
    assert ate == 1.5 and lb < ate < ub


def test_ipw_fits_propensity_with_crump_trimming():
    # 40 rows, two covariates, no randomness: treated when the first covariate is positive, five rows flipped so the
    # arms overlap (the old test's design on fixed data)
    X = np.array([[((5 * i) % 11) / 5.0 - 1.0, ((7 * i) % 13) / 6.0 - 1.0] for i in range(N)], dtype=np.float32)
    t = np.array([1 if X[i, 0] > 0 else 0 for i in range(N)], dtype=np.int64)
    for i in range(5):
        t[i] = 1 - t[i]
    y = np.array([float(X[i, 1]) + 2.0 * float(t[i]) for i in range(N)])
    est = causal.IPWEstimator(trim="crump").fit(X, t, y)
    assert est.n_iter_ > 0 and np.asarray(est.propensity_).shape == (N,)
    assert est.trim_bounds_[0] >= 0.0


def test_propensity_model_trim_and_overlap_objects():
    X = np.array([[0.0], [1.0], [2.0], [3.0]], dtype=np.float32)
    m = causal.LogisticRegressionPropensityModel()
    assert m.fit(X, [0, 1, 0, 1]) is m
    assert np.asarray(m.coef_).shape == (1,) and isinstance(m.intercept_, float) and m.n_features_in_ == 1
    p = np.asarray(m.predict(X))
    assert p.shape == (4,) and all(1e-3 <= v <= 1 - 1e-3 for v in p.tolist())
    p2, fitted = causal.compute_propensity_score(X, [0, 1, 0, 1], X_pred=X[:2])
    assert np.asarray(p2).shape == (2,) and isinstance(fitted, causal.LogisticRegressionPropensityModel)
    # the default model is made with the constructor's own defaults plus clip_bounds and device
    expected = causal.LogisticRegressionPropensityModel(clip_bounds=(0.01, 0.99)).get_params(deep=False)
    _, made = causal.compute_propensity_score(X, [0, 1, 0, 1], clip_bounds=(0.01, 0.99))
    got = made.get_params(deep=False)
    for name in ("C", "penalty", "tol", "max_iter", "fit_intercept", "device"):
        assert got[name] == expected[name], name
    assert tuple(got["clip_bounds"]) == tuple(expected["clip_bounds"]) == (0.01, 0.99)
    keep, band = causal.trim_propensity([0.1, 0.9, 0.0999], method="bounds", bounds=(0.1, 0.9))
    assert np.asarray(keep).tolist() == [1, 1, 0]
    assert tuple(band) == (0.1, 0.9)
    keep, band = causal.trim_propensity([0.5, 0.5, 0.5, 0.5, 0.01])
    assert np.asarray(keep).tolist() == [1, 1, 1, 1, 0]
    assert band[0] == pytest.approx(0.5 - math.sqrt(0.125), rel=1e-14)
    r = causal.overlap_diagnostics(None, [0, 1, 0, 1], [0.2, 0.3, 0.6, 0.7])
    assert type(r).__name__ == "OverlapResult" and r.n_outside_support == 2
    assert np.asarray(r.common_support).tolist() == [0.3, 0.6]
    assert r.smd_unweighted is None
    r = causal.overlap_diagnostics(np.array([[1], [3], [1], [5]], dtype=np.float32), [0, 1, 0, 1],
                                   [0.2, 0.3, 0.6, 0.7])
    assert np.asarray(r.smd_unweighted)[0] == 3.0


@pytest.mark.parametrize("call,kind,text", [
    (lambda: causal.IPWEstimator().fit(None, [0, 2, 0, 1], Y4, p=HALF), ValueError, "binary"),
    (lambda: causal.IPWEstimator().fit(None, [1, 1, 1, 1], Y4, p=HALF), ValueError, "both treated"),
    (lambda: causal.IPWEstimator().fit(None, T4, [1.0, float("nan"), 3.0, 5.0], p=HALF), ValueError, "finite"),
    (lambda: causal.IPWEstimator(estimand="atc").fit(None, T4, Y4, p=HALF), ValueError, "estimand"),
    (lambda: causal.IPWEstimator(weighting="raw").fit(None, T4, Y4, p=HALF), ValueError, "weighting"),
    (lambda: causal.IPWEstimator().fit(None, T4, Y4), ValueError, "X is required"),
    (lambda: causal.IPWEstimator(clip_bounds=(0.0, 1.0)).fit(None, T4, Y4, p=HALF), ValueError, "clip_bounds"),
    (lambda: causal.IPWEstimator(propensity_model=object()).fit(np.zeros((4, 1), np.float32), T4, Y4), TypeError,
     "propensity_model"),
    (lambda: causal.compute_propensity_score(np.zeros((4, 1), np.float32), T4, calibrate_p=True),
     NotImplementedError, "calibrate_p"),
    (lambda: causal.trim_propensity([0.0, 0.5]), ValueError, "strictly between"),
    (lambda: causal.trim_propensity([0.2, 0.5], method="tails"), ValueError, "method"),
], ids=["treatment-2", "one-arm", "nan-y", "estimand", "weighting", "no-x-no-p", "clip-bounds", "propensity-model",
        "calibrate-p", "trim-open-unit", "trim-method"])
def test_ipw_refusals(call, kind, text):
    with pytest.raises(kind, match=text):
        call()


# ---- DRLearner (old test_causal_dr.py)


def test_dr_defaults():
    p = causal.DRLearner().get_params(deep=False)
    assert p["model_propensity"] == "auto" and p["model_regression"] == "auto" and p["cv"] == 2
    assert p["min_propensity"] == 1e-6 and p["random_state"] is None and p["model_final"] is None


def test_dr_fit_exact_linear_objects():
    est = causal.DRLearner().fit(YV, TV, X=X40)
    assert est.ate_ == pytest.approx(0.5 + MEAN_X, abs=1e-4)
    assert est.att_ == pytest.approx(0.5 + MEAN_X_TREATED, abs=1e-4)
    assert np.asarray(est.coef_).tolist() == pytest.approx([1.0], abs=1e-4)
    assert est.intercept_ == pytest.approx(0.5, abs=1e-4)
    folds = np.asarray(est.folds_)
    assert folds.dtype == np.int64 and set(folds.tolist()) == {0, 1}
    assert np.asarray(est.effect(X40[:3])).shape == (3,)
    assert est.ate(X40) == pytest.approx(est.ate_, abs=1e-4)
    lo, hi = est.ate_interval()
    assert lo <= est.ate_ <= hi
    again = causal.DRLearner().fit(YV, TV, X=X40)
    assert np.asarray(again.pseudo_outcome_).tobytes() == np.asarray(est.pseudo_outcome_).tobytes()


def test_dr_controls_only_and_given_models():
    W = np.array([[x, math.cos(i)] for i, x in enumerate(XV_LIST)], dtype=np.float32)
    est = causal.DRLearner(cv=3, random_state=4, model_regression=ml.Ridge(alpha=0.5),
                           model_propensity=ml.LogisticRegression(C=10.0)).fit(YV, TV, W=W)
    assert est.coef_ is None and est.n_features_in_ == 0
    assert np.asarray(est.effect()).shape == (1,) and est.ate() == est.ate_


def test_dr_fold_rule_admits_cv_twenty():
    # 20 treated and 20 control rows: cv=20 leaves 19 of each outside every fold (the fold rule refuses only fewer
    # than two)
    causal.DRLearner(cv=20).fit(YV, TV, X=X40)


@pytest.mark.parametrize("call,kind,text", [
    (lambda: causal.DRLearner().fit(YV, TV), ValueError, "X or W"),
    (lambda: causal.DRLearner(cv=1).fit(YV, TV, X=X40), ValueError, "cv"),
    (lambda: causal.DRLearner(cv=2).fit(YV, np.array([1, 1, 1] + [0] * (N - 3)), X=X40), ValueError,
     "two rows outside"),
    (lambda: causal.DRLearner().fit(YV, TV, X=X40, sample_weight=np.ones(N)), NotImplementedError, "sample_weight"),
    (lambda: causal.DRLearner(model_final=object()).fit(YV, TV, X=X40), NotImplementedError, "model_final"),
    (lambda: causal.DRLearner(model_regression=object()).fit(YV, TV, X=X40), TypeError, "model_regression"),
    (lambda: causal.DRLearner(random_state=-1).fit(YV, TV, X=X40), ValueError, "random_state"),
], ids=["no-covariates", "cv-1", "fold-rule", "sample-weight", "model-final", "model-regression", "random-state"])
def test_dr_refusals_at_fit(call, kind, text):
    with pytest.raises(kind, match=text):
        call()


def test_dr_refusals_after_fit():
    est = causal.DRLearner().fit(YV, TV, X=X40)
    with pytest.raises(ValueError, match="T0"):
        est.effect(X40, T0=1, T1=0)
    with pytest.raises(ValueError, match="features"):
        est.effect(np.zeros((2, 2), np.float32))


# ---- NearestNeighborMatch (old test_causal_match.py)


def test_match_defaults():
    p = causal.NearestNeighborMatch().get_params(deep=False)
    assert p["caliper"] == 0.2 and p["replace"] is False and p["ratio"] == 1 and p["shuffle"] is True
    assert p["random_state"] is None and p["n_jobs"] == -1


def test_match_pairs_and_att_objects():
    m = causal.NearestNeighborMatch(caliper=None, replace=True, shuffle=False)
    treated, control = m.match(S7, T7)
    assert np.asarray(treated).dtype == np.int64
    assert np.asarray(treated).tolist() == [1, 3, 6] and np.asarray(control).tolist() == [4, 2, 2]
    att, se = m.estimate_att(Y7, S7, T7)
    assert att == pytest.approx(8 / 3, rel=1e-15) and se == pytest.approx(math.sqrt(7) / 3, rel=1e-14)
    assert m.n_matched_ == 3 and math.isinf(m.caliper_)
    lo, hi = m.att_interval()
    assert lo < att < hi
    g = causal.NearestNeighborMatch(caliper=None, shuffle=False)
    assert np.asarray(g.match(S7, T7)[1]).tolist() == [4, 2, 5]
    k = causal.NearestNeighborMatch(caliper=None, replace=True, ratio=2, shuffle=False)
    assert np.asarray(k.match(S7, T7)[1]).tolist() == [4, 5, 2, 4, 2, 4]


@pytest.mark.parametrize("call,text", [
    (lambda: causal.NearestNeighborMatch(ratio=0).match(S7, T7), "ratio"),
    (lambda: causal.NearestNeighborMatch(caliper=-1.0).match(S7, T7), "caliper"),
    (lambda: causal.NearestNeighborMatch(n_jobs=4).match(S7, T7), "n_jobs"),
    (lambda: causal.NearestNeighborMatch().estimate_att(Y7[:3], S7, T7), "values"),
    (lambda: causal.NearestNeighborMatch().match(S7, [0, 1, 2, 1, 0, 0, 1]), "binary"),
], ids=["ratio", "caliper", "n-jobs", "y-length", "treatment-2"])
def test_match_refusals(call, text):
    with pytest.raises(ValueError, match=text):
        call()


# ---- the meta-learners and the uplift refusals (old test_causal_uplift.py)


def test_meta_learners_objects():
    s = causal.SLearner().fit(np.array([1.0 + 2.0 * x + 0.5 * (i % 2) for i, x in enumerate(XV_LIST)]), TV, X=X40)
    assert np.asarray(s.models_coef_).shape == (1, 3)
    assert all(abs(v - 0.5) <= 1e-4 for v in np.asarray(s.effect(X40)).tolist())
    for est in (causal.TLearner(), causal.XLearner(),
                causal.TLearner(models=(ml.Ridge(alpha=1e-6), ml.Ridge(alpha=1e-6)))):
        est.fit(YV, TV, X=X40)
        effect = np.asarray(est.effect(X40)).tolist()
        assert all(abs(e - (0.5 + x)) <= 1e-3 for e, x in zip(effect, XV_LIST))
        assert est.ate(X40) == pytest.approx(0.5 + MEAN_X, abs=1e-3)
        assert np.asarray(est.predict(X40)).tobytes() == np.asarray(est.effect(X40)).tobytes()
    assert np.asarray(causal.XLearner().fit(YV, TV, X=X40).models_coef_).shape == (5, 2)


@pytest.mark.parametrize("call,kind,text", [
    (lambda: causal.uplift_auc_score([2, 0, 1, 0], UU, TU), ValueError, "binary"),
    (lambda: causal.uplift_curve(YU, UU[:3], TU), ValueError, "values"),
    (lambda: causal.TLearner().fit(XV, TV, X=None), ValueError, "X is required"),
    (lambda: causal.TLearner(models=object()).fit(XV, TV, X=X40), TypeError, "models"),
    (lambda: causal.TLearner(models=(None, None, None)).fit(XV, TV, X=X40), ValueError, "two"),
    (lambda: causal.SLearner(allow_missing=True).fit(XV, TV, X=X40), NotImplementedError, "allow_missing"),
], ids=["y-binary", "uplift-length", "x-required", "models-type", "models-three", "allow-missing"])
def test_uplift_and_learner_refusals(call, kind, text):
    with pytest.raises(kind, match=text):
        call()


def test_learner_refusals_after_fit():
    est = causal.TLearner().fit(XV, TV, X=X40)
    with pytest.raises(ValueError, match="features"):
        est.effect(np.zeros((2, 3), np.float32))
    with pytest.raises(ValueError, match="T0"):
        est.effect(X40, T0=1)


# ---- digest_ (old test_causal_digest.py)


def test_unfitted_objects_have_no_digest():
    for obj in (causal.LogisticRegressionPropensityModel(), causal.IPWEstimator(), causal.DRLearner(),
                causal.NearestNeighborMatch(), causal.SLearner(), causal.TLearner(), causal.XLearner()):
        assert not hasattr(obj, "digest_"), type(obj).__name__


def test_a_read_only_call_leaves_the_digest():
    if ml.column()["numeric_mode"] == "fast":
        pytest.skip("digest_ exists in identical mode only (test_conformance.py checks the fast refusal)")
    model = causal.LogisticRegressionPropensityModel().fit(X8, T8)
    first = model.digest_
    model.predict(X8)
    assert _hex(first) and model.digest_ == first
    assert causal.LogisticRegressionPropensityModel().fit(X8, T8).digest_ == first
    ipw = causal.IPWEstimator().fit(None, T8, Y8, p=[0.5] * 8)
    before = ipw.digest_
    ipw.conf_int(0.1)
    assert ipw.digest_ == before
    t_learner = causal.TLearner().fit(Y8, T8, X=X8)
    before = t_learner.digest_
    t_learner.effect(X8)
    assert _hex(before) and t_learner.digest_ == before
    assert causal.SLearner().fit(Y8, T8, X=X8).digest_ != before
