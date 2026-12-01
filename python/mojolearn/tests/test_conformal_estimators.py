# SPDX-License-Identifier: Apache-2.0
"""mojolearn.conformal's estimator wrappers at the Python API boundary (lane nf-conformal, 2026-12-01): MAPIE's
method sequence, the attributes and objects returned, and the refusals (a non-mojolearn estimator, a prefit misuse,
a changed confidence level)."""
import numpy as np
import pytest

import mojolearn
from mojolearn.conformal import SplitConformalClassifier, SplitConformalRegressor

X = np.round(np.linspace(-1.0, 1.0, 120).reshape(60, 2), 3)
Y = np.round(2.0 * X[:, 0] - X[:, 1] + 0.1 * np.sin(np.arange(60.0)), 3)
YC = (X[:, 0] + 0.3 * X[:, 1] > 0.0).astype(np.float64)


def test_regressor_sequence_and_attributes():
    scr = SplitConformalRegressor(mojolearn.LinearRegression(), confidence_level=[0.8, 0.9], prefit=False)
    assert scr.fit(X[:30], Y[:30]) is scr
    assert scr.conformalize(X[30:50], Y[30:50]) is scr
    scores = np.asarray(scr.conformity_scores_)
    assert scores.shape == (20,) and np.all(scores >= 0.0)
    y_pred, iv = scr.predict_interval(X[50:])
    iv = np.asarray(iv)
    assert iv.shape == (10, 2, 2)
    assert np.all(iv[:, 0, :] <= np.asarray(y_pred, dtype=np.float64)[:, None])
    assert np.all(iv[:, 0, 1] <= iv[:, 0, 0]) and np.all(iv[:, 1, 1] >= iv[:, 1, 0])
    np.testing.assert_array_equal(np.asarray(scr.predict(X[50:])), np.asarray(y_pred))


def test_regressor_prefit():
    est = mojolearn.LinearRegression().fit(X[:30], Y[:30])
    scr = SplitConformalRegressor(est, confidence_level=0.9).conformalize(X[30:50], Y[30:50])
    assert scr.estimator_ is est
    with pytest.raises(ValueError, match="prefit"):
        scr.fit(X[:30], Y[:30])


def test_regressor_refusals():
    with pytest.raises(ValueError, match="not fitted"):
        SplitConformalRegressor(mojolearn.LinearRegression(), prefit=False).conformalize(X[30:50], Y[30:50])
    with pytest.raises(ValueError, match="residual_normalized"):
        SplitConformalRegressor(mojolearn.LinearRegression().fit(X, Y),
                                conformity_score="residual_normalized").conformalize(X, Y)
    scr = SplitConformalRegressor(mojolearn.LinearRegression().fit(X, Y), confidence_level=0.9).conformalize(X, Y)
    scr.confidence_level = 0.8
    with pytest.raises(ValueError, match="confidence_level changed"):
        scr.predict_interval(X[:2])

    class NotMojolearn:
        def predict(self, X):
            return X[:, 0]

    with pytest.raises(TypeError):
        SplitConformalRegressor(NotMojolearn()).conformalize(X, Y)


def test_classifier_sequence():
    scc = SplitConformalClassifier(mojolearn.LogisticRegression(), confidence_level=0.8, prefit=False,
                                   conformity_score="aps", random_state=3)
    scc.fit(X[::2], YC[::2]).conformalize(X[1::2], YC[1::2])
    y_pred, sets = scc.predict_set(X[:5])
    sets = np.asarray(sets)
    assert sets.shape == (5, 2, 1) and sets.dtype == np.uint8
    _, rnd = scc.predict_set(X[:5], conformity_score_params={"include_last_label": "randomized"})
    assert np.all(np.asarray(rnd) <= sets)
    with pytest.raises(ValueError, match="include_last_label"):
        scc.predict_set(X[:5], conformity_score_params={"k": 1})


def test_classifier_unknown_label():
    scc = SplitConformalClassifier(mojolearn.LogisticRegression().fit(X, YC), confidence_level=0.8)
    with pytest.raises(ValueError, match="classes_"):
        scc.conformalize(X[:4], [0.0, 1.0, 2.0, 0.0])
