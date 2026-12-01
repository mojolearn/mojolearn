# SPDX-License-Identifier: Apache-2.0
"""mojolearn.conformal conformalized quantile regression at the Python API boundary (lane nf-conformal,
2026-12-01): the array function's two corrections, ConformalizedQuantileRegressor's method sequence over
QuantileRegressor and over a list of three estimators, and the refusals. The band values are the hand-solved case of
conformal/checks/conformal_suite.mojo."""
import numpy as np
import pytest

import mojolearn
from mojolearn import conformal

Y = [3.0, 3.5, 1.0, 1.0]


def test_cqr_corrections():
    sym = np.asarray(conformal.conformalized_quantile_interval([0.0], [2.0], Y, [0.0] * 4, [2.0] * 4,
                                                               confidence_level=0.5, symmetric_correction=True))
    assert sym.shape == (1, 2, 1) and sym[0, :, 0].tolist() == [-1.0, 3.0]
    asym = np.asarray(conformal.conformalized_quantile_interval([0.0], [2.0], Y, [0.0] * 4, [2.0] * 4,
                                                                confidence_level=0.5))
    assert asym[0, :, 0].tolist() == [1.0, 3.5]


def test_cqr_refusals():
    with pytest.raises(ValueError, match="one float"):
        conformal.conformalized_quantile_interval([0.0], [2.0], Y, [0.0] * 4, [2.0] * 4, confidence_level=[0.5, 0.8])
    with pytest.raises(ValueError, match="rows"):
        conformal.conformalized_quantile_interval([0.0], [2.0], Y, [0.0] * 3, [2.0] * 4)


X = np.round(np.linspace(0.0, 1.0, 120).reshape(60, 2), 4)
YR = np.round(X[:, 0] + 0.1 * np.sin(np.arange(60.0)), 4)


def test_cqr_regressor_sequence():
    cqr = conformal.ConformalizedQuantileRegressor(mojolearn.QuantileRegressor(alpha=0.0, max_iter=200),
                                                   confidence_level=0.8)
    assert cqr.fit(X[:40], YR[:40]) is cqr
    assert [type(e).__name__ for e in cqr.estimators_] == ["QuantileRegressor"] * 3
    assert [e.quantile for e in cqr.estimators_] == [(1.0 - 0.8) * 0.5, 1.0 - (1.0 - 0.8) * 0.5, 0.5]
    cqr.conformalize(X[40:55], YR[40:55])
    assert np.asarray(cqr.conformity_scores_).shape == (15, 2)
    y_pred, iv = cqr.predict_interval(X[55:])
    assert np.asarray(iv).shape == (5, 2, 1)
    np.testing.assert_array_equal(np.asarray(cqr.predict(X[55:])), np.asarray(y_pred))


def test_cqr_regressor_list_and_refusals():
    models = [mojolearn.QuantileRegressor(quantile=q, alpha=0.0, max_iter=200).fit(X[:40], YR[:40])
              for q in (0.1, 0.9, 0.5)]
    cqr = conformal.ConformalizedQuantileRegressor(models, confidence_level=0.8, prefit=True)
    cqr.conformalize(X[40:55], YR[40:55])
    assert cqr.estimators_[0] is models[0]
    with pytest.raises(ValueError, match="prefit"):
        cqr.fit(X, YR)
    with pytest.raises(TypeError, match="QuantileRegressor"):
        conformal.ConformalizedQuantileRegressor(mojolearn.LinearRegression()).fit(X, YR)
    with pytest.raises(ValueError, match="three"):
        conformal.ConformalizedQuantileRegressor(models[:2], prefit=True).conformalize(X, YR)
