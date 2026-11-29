# SPDX-License-Identifier: Apache-2.0
"""mojolearn.CoxPHFitter and the survival metrics at the Python API boundary (lane survival-2, 2026-11-29):
parameters, admission and refusals, the attributes and objects returned. The expected values are hand-computed
fixtures (checks/native_tests/survival_cox_check.mojo checks the kernels exactly); no reference is computed here."""
import math

import numpy as np
import pytest

import mojolearn

X = [[1.0, 0.3], [0.0, -0.2], [2.0, 0.5], [0.5, 0.1], [1.5, -0.4], [0.2, 0.0], [1.1, 0.8], [0.7, -0.6]]
T = [5.0, 3.0, 6.0, 2.0, 4.0, 8.0, 7.0, 1.0]
E = [1, 1, 0, 1, 1, 0, 1, 1]


def test_defaults_and_parameters():
    c = mojolearn.CoxPHFitter()
    assert (c.alpha, c.baseline_estimation_method, c.penalizer, c.strata, c.l1_ratio) == (0.05, "breslow", 0.0, None, 0.0)
    assert (c.n_baseline_knots, c.knots, c.breakpoints, c.ties, c.device) == (None, None, None, "efron", None)


def test_fit_attributes():
    c = mojolearn.CoxPHFitter().fit(X, T, E)
    assert c.fit(X, T, E) is c
    for name in ("params_", "hazard_ratios_", "standard_errors_", "norm_mean_", "norm_std_", "score_"):
        a = np.asarray(getattr(c, name))
        assert a.shape == (2,) and a.dtype == np.float64, name
    np.testing.assert_allclose(np.asarray(c.hazard_ratios_), np.exp(np.asarray(c.params_)), rtol=1e-14)
    assert np.asarray(c.variance_matrix_).shape == (2, 2)
    assert np.asarray(c.confidence_intervals_).shape == (2, 2)
    assert set(c.summary) >= {"coef", "exp(coef)", "se(coef)", "z", "p", "coef lower 95%", "coef upper 95%"}
    u = np.asarray(c.baseline_timeline_)
    np.testing.assert_array_equal(u, sorted(set(T)))
    assert np.asarray(c.baseline_hazard_).shape == u.shape
    cum = np.asarray(c.baseline_cumulative_hazard_)
    assert np.all(np.diff(cum) >= 0)
    np.testing.assert_allclose(np.asarray(c.baseline_survival_), np.exp(-cum), rtol=1e-14)
    assert 0.0 <= c.concordance_index_ <= 1.0
    assert c.converged_ is True and c.iterations_ >= 1
    assert c.log_likelihood_ >= c.log_likelihood_null_
    assert c.n_samples_ == 8 and c.n_features_in_ == 2 and c.n_events_ == 6
    assert c.AIC_partial_ == pytest.approx(-2 * c.log_likelihood_ + 4)


def test_null_loglik_hand_value():
    # times [1, 2, 3], every event: the null log partial likelihood is -log 6
    c = mojolearn.CoxPHFitter().fit([[1.0], [0.0], [2.0]], [1.0, 2.0, 3.0])
    assert c.log_likelihood_null_ == pytest.approx(-math.log(6.0), rel=1e-13)


def test_predictions():
    c = mojolearn.CoxPHFitter().fit(X, T, E)
    ph = np.asarray(c.predict_partial_hazard(X))
    np.testing.assert_allclose(np.log(ph), np.asarray(c.predict_log_partial_hazard(X)), rtol=1e-12, atol=1e-14)
    s = np.asarray(c.predict_survival_function(X))
    assert s.shape == (len(set(T)), 8)
    np.testing.assert_allclose(s, np.exp(-np.asarray(c.predict_cumulative_hazard(X))), rtol=1e-14)
    s2 = np.asarray(c.predict_survival_function(X, times=[0.5, 4.5]))
    assert s2.shape == (2, 8) and np.all(s2[0] == 1.0)
    assert np.asarray(c.predict_median(X)).shape == (8,)
    assert np.asarray(c.predict_percentile(X, p=0.9)).shape == (8,)
    assert np.asarray(c.predict_expectation(X)).shape == (8,)
    r = c.log_likelihood_ratio_test()
    assert r.degrees_of_freedom == 2 and 0.0 <= r.p_value <= 1.0
    assert r.test_statistic == pytest.approx(2 * (c.log_likelihood_ - c.log_likelihood_null_))


def test_options_strata_weights_robust():
    g = ["a", "b"] * 4
    c = mojolearn.CoxPHFitter(penalizer=0.1, l1_ratio=0.5, ties="breslow").fit(
        X, T, E, strata=g, weights=[1, 2, 1, 1, 2, 1, 1, 1], robust=True, fit_options={"max_steps": 50})
    assert c.strata_ == ["a", "b"]
    assert np.asarray(c.baseline_hazard_).shape == (len(set(T)), 2)
    assert np.asarray(c.predict_survival_function(X, strata=g)).shape[1] == 8
    with pytest.raises(ValueError):
        c.predict_partial_hazard(X, strata=["z"] * 8)
    mojolearn.CoxPHFitter().fit(X, T, E, cluster=[0, 0, 1, 1, 2, 2, 3, 3])


def test_refusals():
    with pytest.raises(ValueError, match="breslow"):
        mojolearn.CoxPHFitter(baseline_estimation_method="spline").fit(X, T, E)
    with pytest.raises(ValueError, match="ties"):
        mojolearn.CoxPHFitter(ties="exact").fit(X, T, E)
    with pytest.raises(ValueError):
        mojolearn.CoxPHFitter(device="gpu").fit(X, T, E)
    with pytest.raises(ValueError, match="entry"):
        mojolearn.CoxPHFitter().fit(X, T, E, entry=[0] * 8)
    with pytest.raises(ValueError, match="show_progress"):
        mojolearn.CoxPHFitter().fit(X, T, E, show_progress=True)
    with pytest.raises(ValueError, match="constant"):
        mojolearn.CoxPHFitter().fit([[1.0, 0.0]] * 8, T, E)
    with pytest.raises(ValueError, match="0 and 1"):
        mojolearn.CoxPHFitter().fit(X, T, [2] * 8)
    with pytest.raises(ValueError, match="fit_options"):
        mojolearn.CoxPHFitter().fit(X, T, E, fit_options={"tolerance": 1})
    with pytest.raises(ValueError, match="not fitted"):
        mojolearn.CoxPHFitter().predict_partial_hazard(X)


def test_concordance_forms():
    assert mojolearn.concordance_index([1, 2, 3, 4], [1, 2, 3, 4]) == 1.0
    assert mojolearn.concordance_index([1, 2, 3, 4], [4, 3, 2, 1]) == 0.0
    assert mojolearn.concordance_index([1, 2, 3], [1, 1, 1]) == 0.5
    out = mojolearn.concordance_index_censored([True, True, False], [1.0, 2.0, 3.0], [3.0, 2.0, 1.0])
    assert out == (1.0, 3, 0, 0, 0)
    out = mojolearn.concordance_index_censored(np.array([True, False]), [1.0, 1.0], [2.0, 1.0])
    assert out[0] == 1.0 and out[4] == 1  # a censoring at an event's time is comparable


def test_ipcw_auc_brier():
    train = (np.array([1, 0, 1, 0, 1, 1], dtype=bool), np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]))
    test = (np.array([1, 1, 0, 1], dtype=bool), np.array([1.5, 2.5, 3.5, 4.5]))
    risk = np.array([4.0, 3.0, 2.0, 1.0])
    out = mojolearn.concordance_index_ipcw(train, test, risk)
    assert len(out) == 5 and out[0] == 1.0
    auc, mean_auc = mojolearn.cumulative_dynamic_auc(train, test, risk, [2.0, 3.0])
    assert np.asarray(auc).shape == (2,) and 0.0 <= mean_auc <= 1.0
    surv = np.full((4, 2), 0.5)
    times, scores = mojolearn.brier_score(train, test, surv, [2.0, 3.0])
    np.testing.assert_array_equal(np.asarray(times), [2.0, 3.0])
    assert np.asarray(scores).shape == (2,)
    assert mojolearn.integrated_brier_score(train, test, surv, [2.0, 3.0]) >= 0.0
    with pytest.raises(ValueError, match="follow-up"):
        mojolearn.brier_score(train, test, surv, [0.5, 3.0])
    with pytest.raises(ValueError, match="two time points"):
        mojolearn.integrated_brier_score(train, test, surv[:, :1], [2.0])
    with pytest.raises(ValueError):
        mojolearn.concordance_index_ipcw(train, test, risk, device="gpu")
