# SPDX-License-Identifier: Apache-2.0
"""mojolearn.causal's propensity model, trimming, overlap diagnostics and IPWEstimator at the Python API boundary
(lane nf-causal, 2026-12-01): parameters, admission and refusals, the attributes and objects returned. The expected
values are the hand-computed fixtures of causal/checks/ipw_check.mojo, which checks the bodies exactly."""
import math

import numpy as np
import pytest

from mojolearn import causal

Y = [1.0, 2.0, 3.0, 5.0]
T = [0, 1, 0, 1]
HALF = [0.5, 0.5, 0.5, 0.5]


def test_defaults():
    est = causal.IPWEstimator()
    assert est.estimand == "ate" and est.weighting == "hajek" and est.propensity_model is None
    assert est.clip_bounds == (1e-3, 0.999) and est.trim is None and est.alpha == 0.05 and est.device is None
    m = causal.LogisticRegressionPropensityModel()
    assert m.C == 1.0 and m.penalty == "l2" and m.max_iter == 1000 and m.fit_intercept is True


def test_ipw_given_scores():
    est = causal.IPWEstimator().fit(None, T, Y, p=HALF)
    assert est.effect_ == 1.5 and est.mu1_ == 3.5 and est.mu0_ == 2.0
    assert est.stderr_ == pytest.approx(math.sqrt(26.0) / 4.0, rel=1e-14)
    lo, hi = est.conf_int_
    assert lo < 1.5 < hi
    assert est.conf_int(0.05) == pytest.approx(est.conf_int_, rel=1e-14)
    assert np.asarray(est.weights_).dtype == np.float64 and np.asarray(est.kept_).dtype == np.uint8
    assert est.n_kept_ == 4 and est.n_iter_ == 0
    ht = causal.IPWEstimator(weighting="horvitz_thompson").fit(None, T, Y, p=HALF)
    assert ht.effect_ == 1.5 and ht.stderr_ == pytest.approx(math.sqrt(147.0) / 4.0, rel=1e-14)
    att = causal.IPWEstimator(estimand="att", weighting="horvitz_thompson").fit(None, T, Y, p=HALF)
    assert att.effect_ == 1.5 and att.stderr_ == pytest.approx(math.sqrt(90.0) / 4.0, rel=1e-14)
    ate, lb, ub = causal.IPWEstimator().estimate_ate(None, T, Y, p=HALF)
    assert ate == 1.5 and lb < ate < ub


def test_ipw_fits_propensity():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 2)).astype(np.float32)
    t = (X[:, 0] > 0).astype(np.int64)
    t[:5] = 1 - t[:5]
    y = X[:, 1] + 2.0 * t
    est = causal.IPWEstimator(trim="crump").fit(X, t, y)
    assert est.n_iter_ > 0 and np.asarray(est.propensity_).shape == (200,)
    assert est.trim_bounds_[0] >= 0.0


def test_propensity_model_and_trim_and_overlap():
    X = np.array([[0.0], [1.0], [2.0], [3.0]], dtype=np.float32)
    m = causal.LogisticRegressionPropensityModel()
    assert m.fit(X, [0, 1, 0, 1]) is m
    assert np.asarray(m.coef_).shape == (1,) and isinstance(m.intercept_, float) and m.n_features_in_ == 1
    p = np.asarray(m.predict(X))
    assert p.shape == (4,) and np.all((p >= 1e-3) & (p <= 1 - 1e-3))
    p2, fitted = causal.compute_propensity_score(X, [0, 1, 0, 1], X_pred=X[:2])
    assert np.asarray(p2).shape == (2,) and isinstance(fitted, causal.LogisticRegressionPropensityModel)
    # The default model is made natively with the constructor's own defaults plus clip_bounds and device.
    expected = causal.LogisticRegressionPropensityModel(clip_bounds=(0.01, 0.99))
    _, made = causal.compute_propensity_score(X, [0, 1, 0, 1], clip_bounds=(0.01, 0.99))
    for name in ("C", "penalty", "tol", "max_iter", "fit_intercept", "clip_bounds", "device"):
        assert getattr(made, name) == getattr(expected, name), name
    keep, band = causal.trim_propensity([0.1, 0.9, 0.0999], method="bounds", bounds=(0.1, 0.9))
    np.testing.assert_array_equal(np.asarray(keep), [1, 1, 0])
    assert band == (0.1, 0.9)
    keep, band = causal.trim_propensity([0.5, 0.5, 0.5, 0.5, 0.01])
    np.testing.assert_array_equal(np.asarray(keep), [1, 1, 1, 1, 0])
    assert band[0] == pytest.approx(0.5 - math.sqrt(0.125), rel=1e-14)
    r = causal.overlap_diagnostics(None, [0, 1, 0, 1], [0.2, 0.3, 0.6, 0.7])
    assert isinstance(r, causal.OverlapResult) and r.n_outside_support == 2
    np.testing.assert_array_equal(np.asarray(r.common_support), [0.3, 0.6])
    assert r.smd_unweighted is None
    r = causal.overlap_diagnostics(np.array([[1], [3], [1], [5]], dtype=np.float32), [0, 1, 0, 1],
                                   [0.2, 0.3, 0.6, 0.7])
    assert np.asarray(r.smd_unweighted)[0] == 3.0


def test_device_gpu():
    # The causal family runs on the GPU since cov-nf-c-gpu-causal (6c949f483b, 2026-12-01: every public causal name
    # on the GPU image); test_refusals' row that refused device="gpu" everywhere predates it (from 7c1d40bce9, the
    # host-only family) and failed DID NOT RAISE on the Apple GPU wheel of 77389f4a07 (lane TFIX4). The docstring's
    # rule: 'gpu' requires a GPU installation. Refused only on a CPU-only installation; elsewhere the GPU column
    # answers the host column's bits ("Every device returns the same bits").
    import mojolearn
    if str(mojolearn.vendor()) == "cpu":
        with pytest.raises(ValueError, match="gpu|GPU"):
            causal.IPWEstimator(device="gpu").fit(None, T, Y, p=HALF)
    else:
        gpu = causal.IPWEstimator(device="gpu").fit(None, T, Y, p=HALF)
        cpu = causal.IPWEstimator(device="cpu").fit(None, T, Y, p=HALF)
        assert gpu.vendor_used() != "cpu" and cpu.vendor_used() == "cpu"
        assert (gpu.effect_, gpu.stderr_, gpu.mu1_, gpu.mu0_) == (cpu.effect_, cpu.stderr_, cpu.mu1_, cpu.mu0_)


def test_refusals():
    with pytest.raises(ValueError, match="binary"):
        causal.IPWEstimator().fit(None, [0, 2, 0, 1], Y, p=HALF)
    with pytest.raises(ValueError, match="both treated"):
        causal.IPWEstimator().fit(None, [1, 1, 1, 1], Y, p=HALF)
    with pytest.raises(ValueError, match="finite"):
        causal.IPWEstimator().fit(None, T, [1.0, np.nan, 3.0, 5.0], p=HALF)
    with pytest.raises(ValueError, match="estimand"):
        causal.IPWEstimator(estimand="atc").fit(None, T, Y, p=HALF)
    with pytest.raises(ValueError, match="weighting"):
        causal.IPWEstimator(weighting="raw").fit(None, T, Y, p=HALF)
    with pytest.raises(ValueError, match="X is required"):
        causal.IPWEstimator().fit(None, T, Y)
    with pytest.raises(ValueError, match="clip_bounds"):
        causal.IPWEstimator(clip_bounds=(0.0, 1.0)).fit(None, T, Y, p=HALF)
    with pytest.raises(TypeError, match="propensity_model"):
        causal.IPWEstimator(propensity_model=object()).fit(np.zeros((4, 1), np.float32), T, Y)
    with pytest.raises(NotImplementedError, match="calibrate_p"):
        causal.compute_propensity_score(np.zeros((4, 1), np.float32), T, calibrate_p=True)
    with pytest.raises(ValueError, match="strictly between"):
        causal.trim_propensity([0.0, 0.5])
    with pytest.raises(ValueError, match="method"):
        causal.trim_propensity([0.2, 0.5], method="tails")
