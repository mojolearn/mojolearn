# SPDX-License-Identifier: Apache-2.0
"""mojolearn.conformal cross-conformal prediction at the Python API boundary (lane nf-conformal, 2026-12-01): the
folds, CV+ / minmax / base from arrays, CrossConformalRegressor's method sequence, and the refusals. The interval
values are the hand-solved case of conformal/checks/conformal_suite.mojo."""
import numpy as np
import pytest

import mojolearn
from mojolearn import conformal

Y = [1.0, 2.0, 3.0, 4.0]
OOF = [1.5, 2.0, 2.0, 5.0]
FOLDS = [0, 0, 1, 1]
MU = [[10.0], [12.0]]


def test_folds():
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


def test_cross_methods():
    plus = np.asarray(conformal.cross_conformal_interval(Y, OOF, FOLDS, MU, confidence_level=0.5))
    assert plus.shape == (1, 2, 1) and plus[0, :, 0].tolist() == [10.0, 13.0]
    minmax = np.asarray(conformal.cross_conformal_interval(Y, OOF, FOLDS, MU, confidence_level=0.5, method="minmax"))
    assert minmax[0, :, 0].tolist() == [9.0, 13.0]
    base = np.asarray(conformal.cross_conformal_interval(Y, OOF, FOLDS, MU, y_pred=[11.0], confidence_level=0.5,
                                                         method="base"))
    assert base[0, :, 0].tolist() == [10.0, 12.0]


def test_cross_refusals():
    with pytest.raises(ValueError, match="fold indices"):
        conformal.cross_conformal_interval(Y, OOF, [0, 0, 2, 1], MU)
    with pytest.raises(ValueError, match="y_pred"):
        conformal.cross_conformal_interval(Y, OOF, FOLDS, MU, method="base")
    with pytest.raises(ValueError, match="method"):
        conformal.cross_conformal_interval(Y, OOF, FOLDS, MU, method="jackknife")
    with pytest.raises(ValueError, match="rows"):
        conformal.cross_conformal_interval(Y, OOF[:3], FOLDS, MU)


X = np.round(np.linspace(-1.0, 1.0, 120).reshape(60, 2), 3)
YR = np.round(2.0 * X[:, 0] - X[:, 1] + 0.1 * np.sin(np.arange(60.0)), 3)


def test_cross_regressor():
    ccr = conformal.CrossConformalRegressor(mojolearn.LinearRegression(), confidence_level=[0.8, 0.9], cv=4,
                                            random_state=0)
    assert ccr.fit_conformalize(X[:50], YR[:50]) is ccr
    assert len(ccr.estimators_) == 4
    assert np.asarray(ccr.folds_).shape == (50,) and np.asarray(ccr.conformity_scores_).shape == (50,)
    y_pred, iv = ccr.predict_interval(X[50:])
    iv = np.asarray(iv)
    assert iv.shape == (10, 2, 2)
    assert np.all(iv[:, 0, 1] <= iv[:, 0, 0]) and np.all(iv[:, 1, 1] >= iv[:, 1, 0])
    np.testing.assert_array_equal(np.asarray(ccr.predict(X[50:])), np.asarray(y_pred))
    _, med = ccr.predict_interval(X[50:], aggregate_predictions="median")
    np.testing.assert_array_equal(np.asarray(med), iv)  # the "plus" interval does not read the aggregate
    again = conformal.CrossConformalRegressor(mojolearn.LinearRegression(), confidence_level=[0.8, 0.9], cv=4,
                                              random_state=0).fit_conformalize(X[:50], YR[:50])
    np.testing.assert_array_equal(np.asarray(again.folds_), np.asarray(ccr.folds_))


def test_cross_regressor_refusals():
    with pytest.raises(ValueError, match="groups"):
        conformal.CrossConformalRegressor(mojolearn.LinearRegression()).fit_conformalize(X, YR, groups=np.zeros(60))
    with pytest.raises(TypeError, match="cv"):
        conformal.CrossConformalRegressor(mojolearn.LinearRegression(), cv=mojolearn.model_selection.KFold(3)
                                          ).fit_conformalize(X, YR)
    with pytest.raises(ValueError, match="fit_conformalize"):
        conformal.CrossConformalRegressor(mojolearn.LinearRegression()).predict_interval(X[:2])
