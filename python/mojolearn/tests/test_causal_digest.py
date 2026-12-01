# SPDX-License-Identifier: Apache-2.0
"""`digest_` and `training_digest_` of mojolearn.causal's fitted objects at the Python API boundary (lane cov-nf-c,
2026-12-01): an unfitted object has none (AttributeError, so hasattr is False), a fitted one has a 64-digit hex string,
a read-only call leaves it where it was, and the same fit gives the same string. The hashing itself is the shared
native walk (bindings/fitted_digest_door.mojo), checked with the classical families."""
import numpy as np

from mojolearn import causal

X = np.array([[0.0, 1.0], [1.0, 0.5], [2.0, -0.5], [3.0, 0.0], [0.5, 1.5], [2.5, -1.0], [1.5, 0.25], [3.5, 0.75]],
             dtype=np.float32)
T = np.array([0, 0, 1, 1, 0, 1, 0, 1])
Y = np.array([1.0, 1.5, 3.0, 4.5, 0.5, 4.0, 2.0, 5.5])


def _hex(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def test_unfitted_objects_have_no_digest():
    for obj in (causal.LogisticRegressionPropensityModel(), causal.IPWEstimator(), causal.DRLearner(),
                causal.NearestNeighborMatch(), causal.SLearner(), causal.TLearner(), causal.XLearner(),
                causal.OverlapResult()):
        assert not hasattr(obj, "digest_")


def test_fitted_digests_are_stable_and_read_only():
    model = causal.LogisticRegressionPropensityModel().fit(X, T)
    first = model.digest_
    model.predict(X)
    assert _hex(first) and model.digest_ == first
    assert causal.LogisticRegressionPropensityModel().fit(X, T).digest_ == first
    assert _hex(model.training_digest_) and model.training_digest_ != first
    ipw = causal.IPWEstimator().fit(None, T, Y, p=[0.5] * 8)
    before = ipw.digest_
    ipw.conf_int(0.1)
    assert ipw.digest_ == before
    t_learner = causal.TLearner().fit(Y, T, X=X)
    before = t_learner.digest_
    t_learner.effect(X)
    assert _hex(before) and t_learner.digest_ == before
    assert causal.SLearner().fit(Y, T, X=X).digest_ != before


def test_overlap_result_digest():
    r = causal.overlap_diagnostics(X, T, [0.25, 0.3, 0.6, 0.7, 0.2, 0.65, 0.4, 0.75])
    assert _hex(r.digest_)
    again = causal.overlap_diagnostics(X, T, [0.25, 0.3, 0.6, 0.7, 0.2, 0.65, 0.4, 0.75])
    assert again.digest_ == r.digest_
