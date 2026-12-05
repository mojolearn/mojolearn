# SPDX-License-Identifier: Apache-2.0
"""mojolearn.causal's S-, T- and X-learner and the uplift curves and scores at the Python API boundary (lane
nf-causal, 2026-12-01): parameters, admission and refusals, the objects returned. The values are those of
causal/checks/uplift_check.mojo (hand-worked curves; an exact linear model)."""
import numpy as np
import pytest

from mojolearn import causal
from mojolearn import Ridge

Y = [1, 0, 1, 0]
U = [0.9, 0.5, 0.3, 0.1]
T = [1, 1, 0, 0]
N = 40
XV = np.array([((3 * i) % 7) / 8 - 0.375 for i in range(N)])
TV = np.array([i % 2 for i in range(N)])
X = XV.reshape(-1, 1).astype(np.float32)


def test_curves():
    x, y = causal.uplift_curve(Y, U, T)
    np.testing.assert_array_equal(np.asarray(x), [0, 1, 2, 3, 4])
    np.testing.assert_array_equal(np.asarray(y), [0, 1, 1, -1.5, 0])
    np.testing.assert_array_equal(np.asarray(causal.qini_curve(Y, U, T)[1]), [0, 1, 1, -1, 0])
    np.testing.assert_array_equal(np.asarray(causal.uplift_curve(Y, [0.5, 0.5, 0.3, 0.1], T)[0]), [0, 2, 3, 4])
    np.testing.assert_array_equal(np.asarray(causal.perfect_uplift_curve(Y, T)[1]), [0, 1, 2, 1.5, 0])
    np.testing.assert_array_equal(np.asarray(causal.perfect_qini_curve(Y, T)[0]), [0, 1, 4])
    assert causal.uplift_auc_score(Y, U, T) == pytest.approx(1 / 9, rel=1e-14)
    assert causal.qini_auc_score(Y, U, T) == 0.5


def test_learners():
    s = causal.SLearner().fit(1.0 + 2.0 * XV + 0.5 * TV, TV, X=X)
    assert np.asarray(s.models_coef_).shape == (1, 3)
    np.testing.assert_allclose(np.asarray(s.effect(X)), 0.5, atol=1e-4)
    yh = 1.0 + 2.0 * XV + (0.5 + XV) * TV
    for est in (causal.TLearner(), causal.XLearner(), causal.TLearner(models=(Ridge(alpha=1e-6), Ridge(alpha=1e-6)))):
        est.fit(yh, TV, X=X)
        np.testing.assert_allclose(np.asarray(est.effect(X)), 0.5 + XV, atol=1e-3)
        assert est.ate(X) == pytest.approx(0.5 + XV.mean(), abs=1e-3)
        np.testing.assert_array_equal(np.asarray(est.predict(X)), np.asarray(est.effect(X)))
    assert np.asarray(causal.XLearner().fit(yh, TV, X=X).models_coef_).shape == (5, 2)


def test_refusals():
    with pytest.raises(ValueError, match="binary"):
        causal.uplift_auc_score([2, 0, 1, 0], U, T)
    with pytest.raises(ValueError, match="values"):
        causal.uplift_curve(Y, U[:3], T)
    with pytest.raises(ValueError, match="X is required"):
        causal.TLearner().fit(XV, TV, X=None)
    with pytest.raises(TypeError, match="models"):
        causal.TLearner(models=object()).fit(XV, TV, X=X)
    with pytest.raises(ValueError, match="two"):
        causal.TLearner(models=(None, None, None)).fit(XV, TV, X=X)
    with pytest.raises(NotImplementedError, match="allow_missing"):
        causal.SLearner(allow_missing=True).fit(XV, TV, X=X)
    est = causal.TLearner().fit(XV, TV, X=X)
    with pytest.raises(ValueError, match="features"):
        est.effect(np.zeros((2, 3), np.float32))
    with pytest.raises(ValueError, match="T0"):
        est.effect(X, T0=1)
