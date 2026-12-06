# SPDX-License-Identifier: Apache-2.0
"""mojolearn.causal.DRLearner at the Python API boundary (lane nf-causal, 2026-12-01): parameters, admission and
refusals, the attributes and objects returned. The values are those of causal/checks/dr_check.mojo's noiseless
linear model (each arm's least squares is exact, so the pseudo-outcome is 1/2 + x)."""
import numpy as np
import pytest

from mojolearn import causal
from mojolearn import Ridge, LogisticRegression

N = 40
XV = np.array([((3 * i) % 7) / 8 - 0.375 for i in range(N)])
TV = np.array([i % 2 for i in range(N)])
YV = 1.0 + 2.0 * XV + (0.5 + XV) * TV
X = XV.reshape(-1, 1).astype(np.float32)


def test_defaults():
    est = causal.DRLearner()
    assert est.model_propensity == "auto" and est.model_regression == "auto" and est.cv == 2
    assert est.min_propensity == 1e-6 and est.random_state is None and est.model_final is None


def test_fit_exact_linear():
    est = causal.DRLearner().fit(YV, TV, X=X)
    assert est.ate_ == pytest.approx(0.5 + XV.mean(), abs=1e-4)
    assert est.att_ == pytest.approx(0.5 + XV[TV == 1].mean(), abs=1e-4)
    assert np.asarray(est.coef_) == pytest.approx([1.0], abs=1e-4) and est.intercept_ == pytest.approx(0.5, abs=1e-4)
    folds = np.asarray(est.folds_)
    assert folds.dtype == np.int64 and set(folds.tolist()) == {0, 1}
    assert np.asarray(est.effect(X[:3])).shape == (3,)
    assert est.ate(X) == pytest.approx(est.ate_, abs=1e-4)
    lo, hi = est.ate_interval()
    assert lo <= est.ate_ <= hi
    again = causal.DRLearner().fit(YV, TV, X=X)
    np.testing.assert_array_equal(np.asarray(again.pseudo_outcome_), np.asarray(est.pseudo_outcome_))


def test_controls_and_models():
    W = np.stack([XV, np.cos(np.arange(N))], axis=1).astype(np.float32)
    est = causal.DRLearner(cv=3, random_state=4, model_regression=Ridge(alpha=0.5),
                           model_propensity=LogisticRegression(C=10.0)).fit(YV, TV, W=W)
    assert est.coef_ is None and est.n_features_in_ == 0
    assert np.asarray(est.effect()).shape == (1,) and est.ate() == est.ate_


def test_refusals():
    with pytest.raises(ValueError, match="X or W"):
        causal.DRLearner().fit(YV, TV)
    with pytest.raises(ValueError, match="cv"):
        causal.DRLearner(cv=1).fit(YV, TV, X=X)
    # The fold rule (bindings/causal_dr_door.mojo): each arm keeps at least two rows outside every fold. cv=20 over
    # 20 treated and 20 control rows leaves 19 of each outside every fold, and econml's DRLearner (folds stratified
    # by scikit-learn's StratifiedKFold, which refuses only n_splits above the members of every class) fits it; the
    # rule is decided where it applies, a 3-row treated arm and cv=2 (a fold keeps 1 treated row to fit on).
    # Lane PYFIX-E, 2026-12-05: the test expected cv=20 here to be refused, which neither the rule nor econml does.
    causal.DRLearner(cv=20).fit(YV, TV, X=X)
    t3 = np.zeros(N, dtype=TV.dtype)
    t3[:3] = 1
    with pytest.raises(ValueError, match="two rows outside"):
        causal.DRLearner(cv=2).fit(YV, t3, X=X)
    with pytest.raises(NotImplementedError, match="sample_weight"):
        causal.DRLearner().fit(YV, TV, X=X, sample_weight=np.ones(N))
    with pytest.raises(NotImplementedError, match="model_final"):
        causal.DRLearner(model_final=object()).fit(YV, TV, X=X)
    with pytest.raises(TypeError, match="model_regression"):
        causal.DRLearner(model_regression=object()).fit(YV, TV, X=X)
    with pytest.raises(ValueError, match="random_state"):
        causal.DRLearner(random_state=-1).fit(YV, TV, X=X)
    est = causal.DRLearner().fit(YV, TV, X=X)
    with pytest.raises(ValueError, match="T0"):
        est.effect(X, T0=1, T1=0)
    with pytest.raises(ValueError, match="features"):
        est.effect(np.zeros((2, 2), np.float32))
