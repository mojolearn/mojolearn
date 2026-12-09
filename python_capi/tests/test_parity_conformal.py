# SPDX-License-Identifier: Apache-2.0
"""The conformal family at the Python boundary (audit parity-tests E, chunk 2, 2026-12-09): what the old package's
bindings/mojolearn/tests/test_conformal_{aci,cqr,cross,digest,estimators,split}.py held (last at e8b04101e1^) and no
current file does. The kernels' values are the native suite (src/conformal/checks/conformal_suite.mojo, run by
src/checks/native_tests/conformal_suite_check.mojo) and one value per function is the conformance replay
(python_capi/tests/conformance_generated.py FUNCTION_CASES); here: the refusals with their classes and words, the
arrays' shapes and dtypes, the four estimator wrappers' method sequences and attributes (the conformance replay skips
them as nested), and digest_. Every expected value is the old test's literal; nothing is recomputed.

Names called (python_capi/mojolearn_capi/_generated_functions.py `_F_conformal_*`, `FUNCTIONS['conformal']`;
_generated_estimators.py SplitConformalRegressor, SplitConformalClassifier, CrossConformalRegressor,
ConformalizedQuantileRegressor, LinearRegression, LogisticRegression, QuantileRegressor, MODULES['conformal'],
MODULES['model_selection'] KFold; _runtime.py `_Estimator.digest_`, `vendor`).

PARALLEL PLAN: every test is independent (its own estimators, no shared state, no file): `pytest -n <cores>`.
"""
import math

import pytest

import mojolearn_capi as ml

np = pytest.importorskip("numpy")
conformal = ml.conformal

# ---------------------------------------------------------------- adaptive conformal inference

Y_ACI = [1.0, 2.0, 0.5, 3.0]
P_ACI = [0.0, 0.0, 0.0, 0.0]


def test_aci_shapes():
    iv, alpha = conformal.adaptive_conformal_interval(Y_ACI, P_ACI, confidence_level=0.5, gamma=0.1)
    iv, alpha = np.asarray(iv), np.asarray(alpha)
    assert iv.shape == (4, 2, 1) and alpha.shape == (4,)
    assert math.isinf(iv[0, 0, 0]) and math.isinf(iv[0, 1, 0])
    assert iv[1:, :, 0].tolist() == [[-1.0, 1.0], [-2.0, 2.0], [-1.0, 1.0]]
    assert alpha[0] == 0.5 and alpha[1] == 0.5 + 0.1 * 0.5


def test_aci_window_and_fixed_level():
    iv, _ = conformal.adaptive_conformal_interval(Y_ACI, P_ACI, confidence_level=0.5, gamma=0.1, window=1)
    assert np.asarray(iv)[3, :, 0].tolist() == [-0.5, 0.5]
    _, alpha = conformal.adaptive_conformal_interval(Y_ACI, P_ACI, confidence_level=0.5, gamma=0.0)
    assert np.asarray(alpha).tolist() == [0.5] * 4


def test_aci_refusals():
    with pytest.raises(ValueError, match="gamma"):
        conformal.adaptive_conformal_interval(Y_ACI, P_ACI, gamma=-0.1)
    with pytest.raises(ValueError, match="window"):
        conformal.adaptive_conformal_interval(Y_ACI, P_ACI, window=0)
    with pytest.raises(ValueError, match="one float"):
        conformal.adaptive_conformal_interval(Y_ACI, P_ACI, confidence_level=[0.8, 0.9])
    with pytest.raises(ValueError, match="rows"):
        conformal.adaptive_conformal_interval(Y_ACI, P_ACI[:3])


# ---------------------------------------------------------------- conformalized quantile regression

Y_CQR = [3.0, 3.5, 1.0, 1.0]
X_CQR = np.round(np.linspace(0.0, 1.0, 120).reshape(60, 2), 4)
YR_CQR = np.round(X_CQR[:, 0] + 0.1 * np.sin(np.arange(60.0)), 4)


def test_cqr_shape():
    sym = np.asarray(conformal.conformalized_quantile_interval([0.0], [2.0], Y_CQR, [0.0] * 4, [2.0] * 4,
                                                               confidence_level=0.5, symmetric_correction=True))
    assert sym.shape == (1, 2, 1) and sym[0, :, 0].tolist() == [-1.0, 3.0]


def test_cqr_refusals():
    with pytest.raises(ValueError, match="one float"):
        conformal.conformalized_quantile_interval([0.0], [2.0], Y_CQR, [0.0] * 4, [2.0] * 4,
                                                  confidence_level=[0.5, 0.8])
    with pytest.raises(ValueError, match="rows"):
        conformal.conformalized_quantile_interval([0.0], [2.0], Y_CQR, [0.0] * 3, [2.0] * 4)


def test_cqr_regressor_sequence():
    cqr = conformal.ConformalizedQuantileRegressor(ml.QuantileRegressor(alpha=0.0, max_iter=200),
                                                   confidence_level=0.8)
    assert cqr.fit(X_CQR[:40], YR_CQR[:40]) is cqr
    assert [type(e).__name__ for e in cqr.estimators_] == ["QuantileRegressor"] * 3
    assert [e.quantile for e in cqr.estimators_] == [(1.0 - 0.8) * 0.5, 1.0 - (1.0 - 0.8) * 0.5, 0.5]
    cqr.conformalize(X_CQR[40:55], YR_CQR[40:55])
    assert np.asarray(cqr.conformity_scores_).shape == (15, 2)
    y_pred, iv = cqr.predict_interval(X_CQR[55:])
    assert np.asarray(iv).shape == (5, 2, 1)
    np.testing.assert_array_equal(np.asarray(cqr.predict(X_CQR[55:])), np.asarray(y_pred))


def test_cqr_regressor_list_and_refusals():
    models = [ml.QuantileRegressor(quantile=q, alpha=0.0, max_iter=200).fit(X_CQR[:40], YR_CQR[:40])
              for q in (0.1, 0.9, 0.5)]
    cqr = conformal.ConformalizedQuantileRegressor(models, confidence_level=0.8, prefit=True)
    cqr.conformalize(X_CQR[40:55], YR_CQR[40:55])
    assert cqr.estimators_[0] is models[0]
    with pytest.raises(ValueError, match="prefit"):
        cqr.fit(X_CQR, YR_CQR)
    with pytest.raises(TypeError, match="QuantileRegressor"):
        conformal.ConformalizedQuantileRegressor(ml.LinearRegression()).fit(X_CQR, YR_CQR)
    with pytest.raises(ValueError, match="three"):
        conformal.ConformalizedQuantileRegressor(models[:2], prefit=True).conformalize(X_CQR, YR_CQR)


# ---------------------------------------------------------------- cross-conformal

Y_CV = [1.0, 2.0, 3.0, 4.0]
OOF = [1.5, 2.0, 2.0, 5.0]
FOLDS = [0, 0, 1, 1]
MU = [[10.0], [12.0]]
X_CV = np.round(np.linspace(-1.0, 1.0, 120).reshape(60, 2), 3)
YR_CV = np.round(2.0 * X_CV[:, 0] - X_CV[:, 1] + 0.1 * np.sin(np.arange(60.0)), 3)


def test_folds_dtype_seed_forms_and_refusals():
    a = np.asarray(conformal.conformal_folds(103, 5, random_state=42))
    assert a.dtype == np.int32 and a.shape == (103,)
    assert np.bincount(a).tolist() == [21, 21, 21, 20, 20]
    np.testing.assert_array_equal(a, np.asarray(conformal.conformal_folds(103, 5, random_state=np.int64(42))))
    assert np.asarray(conformal.conformal_folds(6, -1)).tolist() == [0, 1, 2, 3, 4, 5]
    with pytest.raises(ValueError, match="n_splits"):
        conformal.conformal_folds(3, 4)
    with pytest.raises(ValueError, match="n_splits"):
        conformal.conformal_folds(3, 1)
    with pytest.raises(TypeError):
        conformal.conformal_folds(3.0, 2)


def test_cross_shape():
    plus = np.asarray(conformal.cross_conformal_interval(Y_CV, OOF, FOLDS, MU, confidence_level=0.5))
    assert plus.shape == (1, 2, 1) and plus[0, :, 0].tolist() == [10.0, 13.0]


def test_cross_refusals():
    with pytest.raises(ValueError, match="fold indices"):
        conformal.cross_conformal_interval(Y_CV, OOF, [0, 0, 2, 1], MU)
    with pytest.raises(ValueError, match="y_pred"):
        conformal.cross_conformal_interval(Y_CV, OOF, FOLDS, MU, method="base")
    with pytest.raises(ValueError, match="method"):
        conformal.cross_conformal_interval(Y_CV, OOF, FOLDS, MU, method="jackknife")
    with pytest.raises(ValueError, match="rows"):
        conformal.cross_conformal_interval(Y_CV, OOF[:3], FOLDS, MU)


def test_cross_regressor():
    ccr = conformal.CrossConformalRegressor(ml.LinearRegression(), confidence_level=[0.8, 0.9], cv=4,
                                            random_state=0)
    assert ccr.fit_conformalize(X_CV[:50], YR_CV[:50]) is ccr
    assert len(ccr.estimators_) == 4
    assert np.asarray(ccr.folds_).shape == (50,) and np.asarray(ccr.conformity_scores_).shape == (50,)
    y_pred, iv = ccr.predict_interval(X_CV[50:])
    iv = np.asarray(iv)
    assert iv.shape == (10, 2, 2)
    assert np.all(iv[:, 0, 1] <= iv[:, 0, 0]) and np.all(iv[:, 1, 1] >= iv[:, 1, 0])
    np.testing.assert_array_equal(np.asarray(ccr.predict(X_CV[50:])), np.asarray(y_pred))
    _, med = ccr.predict_interval(X_CV[50:], aggregate_predictions="median")
    np.testing.assert_array_equal(np.asarray(med), iv)  # the "plus" interval does not read the aggregate
    again = conformal.CrossConformalRegressor(ml.LinearRegression(), confidence_level=[0.8, 0.9], cv=4,
                                              random_state=0).fit_conformalize(X_CV[:50], YR_CV[:50])
    np.testing.assert_array_equal(np.asarray(again.folds_), np.asarray(ccr.folds_))


def test_cross_regressor_refusals():
    with pytest.raises(ValueError, match="groups"):
        conformal.CrossConformalRegressor(ml.LinearRegression()).fit_conformalize(X_CV, YR_CV, groups=np.zeros(60))
    with pytest.raises(TypeError, match="cv"):
        conformal.CrossConformalRegressor(ml.LinearRegression(), cv=ml.model_selection.KFold(3)
                                          ).fit_conformalize(X_CV, YR_CV)
    with pytest.raises(ValueError, match="fit_conformalize"):
        conformal.CrossConformalRegressor(ml.LinearRegression()).predict_interval(X_CV[:2])


# ---------------------------------------------------------------- digest_

X_DG = np.arange(40, dtype=np.float64).reshape(20, 2)
Y_DG = X_DG[:, 0] + 0.5 * X_DG[:, 1] + np.tile([0.25, -0.5, 0.0, 0.75], 5)
IDENTICAL = ml.column()["numeric_mode"] == "identical"
needs_digest = pytest.mark.skipif(not IDENTICAL, reason="digest_ exists in identical mode only")


@needs_digest
def test_split_regressor_digest():
    scr = conformal.SplitConformalRegressor(ml.LinearRegression(), confidence_level=0.8, prefit=False)
    assert not hasattr(scr, "digest_")
    scr.fit(X_DG[:10], Y_DG[:10]).conformalize(X_DG[10:], Y_DG[10:])
    first = scr.digest_
    assert isinstance(first, str) and len(first) == 64
    scr.predict_interval(X_DG[:3])
    scr.predict(X_DG[:3])
    assert scr.digest_ == first
    other = conformal.SplitConformalRegressor(ml.LinearRegression(), confidence_level=0.8, prefit=False)
    other.fit(X_DG[:10], Y_DG[:10]).conformalize(X_DG[12:], Y_DG[12:])
    assert other.digest_ != first


@needs_digest
def test_cross_regressor_digest():
    ccr = conformal.CrossConformalRegressor(ml.LinearRegression(), confidence_level=0.8, cv=3, random_state=1)
    assert not hasattr(ccr, "digest_")
    ccr.fit_conformalize(X_DG, Y_DG)
    first = ccr.digest_
    ccr.predict_interval(X_DG[:4])
    assert len(first) == 64 and ccr.digest_ == first


# ---------------------------------------------------------------- the split wrappers

X_E = np.round(np.linspace(-1.0, 1.0, 120).reshape(60, 2), 3)
Y_E = np.round(2.0 * X_E[:, 0] - X_E[:, 1] + 0.1 * np.sin(np.arange(60.0)), 3)
YC_E = (X_E[:, 0] + 0.3 * X_E[:, 1] > 0.0).astype(np.float64)


def test_regressor_sequence_and_attributes():
    scr = conformal.SplitConformalRegressor(ml.LinearRegression(), confidence_level=[0.8, 0.9], prefit=False)
    assert scr.fit(X_E[:30], Y_E[:30]) is scr
    assert scr.conformalize(X_E[30:50], Y_E[30:50]) is scr
    scores = np.asarray(scr.conformity_scores_)
    assert scores.shape == (20,) and np.all(scores >= 0.0)
    y_pred, iv = scr.predict_interval(X_E[50:])
    iv = np.asarray(iv)
    assert iv.shape == (10, 2, 2)
    assert np.all(iv[:, 0, :] <= np.asarray(y_pred, dtype=np.float64)[:, None])
    assert np.all(iv[:, 0, 1] <= iv[:, 0, 0]) and np.all(iv[:, 1, 1] >= iv[:, 1, 0])
    np.testing.assert_array_equal(np.asarray(scr.predict(X_E[50:])), np.asarray(y_pred))


def test_regressor_prefit():
    est = ml.LinearRegression().fit(X_E[:30], Y_E[:30])
    scr = conformal.SplitConformalRegressor(est, confidence_level=0.9).conformalize(X_E[30:50], Y_E[30:50])
    assert scr.estimator_ is est
    with pytest.raises(ValueError, match="prefit"):
        scr.fit(X_E[:30], Y_E[:30])


def test_regressor_refusals():
    with pytest.raises(ValueError, match="not fitted"):
        conformal.SplitConformalRegressor(ml.LinearRegression(), prefit=False).conformalize(X_E[30:50], Y_E[30:50])
    with pytest.raises(ValueError, match="residual_normalized"):
        conformal.SplitConformalRegressor(ml.LinearRegression().fit(X_E, Y_E),
                                          conformity_score="residual_normalized").conformalize(X_E, Y_E)
    scr = conformal.SplitConformalRegressor(ml.LinearRegression().fit(X_E, Y_E),
                                            confidence_level=0.9).conformalize(X_E, Y_E)
    scr.confidence_level = 0.8
    with pytest.raises(ValueError, match="confidence_level changed"):
        scr.predict_interval(X_E[:2])

    class NotMojolearn:
        def predict(self, X):
            return X[:, 0]

    with pytest.raises(TypeError):
        conformal.SplitConformalRegressor(NotMojolearn()).conformalize(X_E, Y_E)


def test_classifier_sequence():
    scc = conformal.SplitConformalClassifier(ml.LogisticRegression(), confidence_level=0.8, prefit=False,
                                             conformity_score="aps", random_state=3)
    scc.fit(X_E[::2], YC_E[::2]).conformalize(X_E[1::2], YC_E[1::2])
    y_pred, sets = scc.predict_set(X_E[:5])
    sets = np.asarray(sets)
    assert sets.shape == (5, 2, 1) and sets.dtype == np.uint8
    _, rnd = scc.predict_set(X_E[:5], conformity_score_params={"include_last_label": "randomized"})
    assert np.all(np.asarray(rnd) <= sets)
    with pytest.raises(ValueError, match="include_last_label"):
        scc.predict_set(X_E[:5], conformity_score_params={"k": 1})


def test_classifier_unknown_label():
    scc = conformal.SplitConformalClassifier(ml.LogisticRegression().fit(X_E, YC_E), confidence_level=0.8)
    with pytest.raises(ValueError, match="classes_"):
        scc.conformalize(X_E[:4], [0.0, 1.0, 2.0, 0.0])


# ---------------------------------------------------------------- split conformal functions

Y_CAL = [1.0, 2.0, 3.0, 4.0]
P_CAL = [1.5, 2.0, 2.0, 5.0]
PROBA_CAL = [[0.5, 0.25, 0.25], [0.125, 0.625, 0.25], [0.75, 0.125, 0.125]]
Y_CLS = [1, 0, 0]
PROBA_TEST = [[0.5, 0.25, 0.25], [0.25, 0.25, 0.5]]


def test_interval_shape_and_dtype():
    iv = np.asarray(conformal.split_conformal_interval([10.0, 0.0], Y_CAL, P_CAL, confidence_level=[0.5, 0.9]))
    assert iv.shape == (2, 2, 2) and iv.dtype == np.float64
    assert iv[0, :, 0].tolist() == [9.0, 11.0]
    assert iv[1, :, 0].tolist() == [-1.0, 1.0]
    assert iv[0, :, 1].tolist() == [9.0, 11.0]


def test_interval_refusals():
    with pytest.raises(ValueError, match="confidence_level"):
        conformal.split_conformal_interval([1.0], Y_CAL, P_CAL, confidence_level=1.0)
    with pytest.raises(ValueError, match="conformity_score"):
        conformal.split_conformal_interval([1.0], Y_CAL, P_CAL, conformity_score="gamma")
    with pytest.raises(ValueError, match="sigma"):
        conformal.split_conformal_interval([1.0], Y_CAL, P_CAL, conformity_score="residual_normalized")
    with pytest.raises(ValueError, match="sigma"):
        conformal.split_conformal_interval([1.0], Y_CAL, P_CAL, sigma=[1.0])
    with pytest.raises(ValueError, match="positive"):
        conformal.split_conformal_interval([1.0], Y_CAL, P_CAL, conformity_score="residual_normalized",
                                           sigma=[1.0], sigma_conformalize=[1.0, 0.0, 1.0, 1.0])
    with pytest.raises(ValueError, match="rows"):
        conformal.split_conformal_interval([1.0], Y_CAL, P_CAL[:3])
    with pytest.raises(ValueError, match="finite"):
        conformal.split_conformal_interval([float("nan")], Y_CAL, P_CAL)
    if str(ml.vendor()) == "cpu":
        with pytest.raises(ValueError, match="gpu|GPU"):
            conformal.split_conformal_interval([1.0], Y_CAL, P_CAL, device="gpu")
    with pytest.raises(TypeError):
        conformal.split_conformal_interval([1.0], Y_CAL, P_CAL, allow_infinite_bounds=1)


def test_set_shape_and_dtype():
    sets = np.asarray(conformal.split_conformal_set([[0.625, 0.375], [0.5, 0.5]], [0, 1, 1],
                                                    [[0.75, 0.25], [0.5, 0.5], [0.875, 0.125]], confidence_level=0.5))
    assert sets.shape == (2, 2, 1) and sets.dtype == np.uint8
    assert sets[:, :, 0].tolist() == [[1, 0], [1, 1]]


def test_set_refusals():
    with pytest.raises(ValueError, match="class indices"):
        conformal.split_conformal_set(PROBA_TEST, [1, 0, 3], PROBA_CAL)
    with pytest.raises(ValueError, match="class indices"):
        conformal.split_conformal_set(PROBA_TEST, [1, 0, 0.5], PROBA_CAL)
    with pytest.raises(ValueError, match="columns"):
        conformal.split_conformal_set([[0.5, 0.5]], Y_CLS, PROBA_CAL)
    with pytest.raises(ValueError, match="include_last_label"):
        conformal.split_conformal_set(PROBA_TEST, Y_CLS, PROBA_CAL, conformity_score="aps",
                                      include_last_label="sometimes")
    with pytest.raises(ValueError, match="k_reg"):
        conformal.split_conformal_set(PROBA_TEST, Y_CLS, PROBA_CAL, conformity_score="raps", k_reg=-1)
    with pytest.raises(ValueError, match="lambda_reg"):
        conformal.split_conformal_set(PROBA_TEST, Y_CLS, PROBA_CAL, conformity_score="raps", lambda_reg=-0.1)
    with pytest.raises(TypeError, match="random_state"):
        conformal.split_conformal_set(PROBA_TEST, Y_CLS, PROBA_CAL, conformity_score="aps",
                                      include_last_label="randomized", random_state=1.5)


def test_metric_refusals_and_forms():
    iv = np.array([[0.0, 2.0], [0.0, 2.0]])
    assert np.asarray(conformal.classification_mean_width_score(np.array([[1, 1], [1, 0]], dtype=bool))).tolist() \
        == [1.5]
    with pytest.raises(TypeError, match="C-contiguous"):
        conformal.regression_coverage_score([1.0, 5.0], iv.astype(np.float32))
    with pytest.raises(ValueError, match="shape"):
        conformal.regression_mean_width_score(np.zeros((2, 3)))


def test_metrics_read_back_the_functions_output():
    iv = conformal.split_conformal_interval([10.0, 0.0], Y_CAL, P_CAL, confidence_level=[0.5, 0.9])
    assert np.asarray(conformal.regression_coverage_score([10.5, 3.0], iv)).tolist() == [0.5, 0.5]
    assert np.asarray(conformal.regression_mean_width_score(iv)).tolist() == [2.0, 2.0]
