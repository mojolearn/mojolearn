# SPDX-License-Identifier: Apache-2.0
"""CoxPHFitter and the survival metrics at the Python boundary: what the old package's bindings/mojolearn/tests/
test_survival_cox.py (last at e8b04101e1^) checked there and no current file did (audit parity-tests E, chunk 7): the
parameters and defaults, admission and refusals in words with their classes, the attributes, their shapes and dtypes,
the objects returned (summary, the likelihood-ratio result, the concordance tuples), strata / weights / robust /
cluster / entry / batch_mode spellings, and the device column's words equal to the CPU column's.

The relations the old test computed with NumPy (hazard ratios = exp(params), baseline survival = exp(-cumulative
hazard), partial hazard = exp(log partial hazard), survival = exp(-cumulative hazard) and its interpolation, AIC, the
likelihood-ratio statistic) are the native check src/checks/native_tests/parity_survival.mojo; the hand values
(null log likelihood -log 6, pair counts) are src/checks/native_tests/survival_cox_check.mojo. No expected value is
computed with NumPy here: expected values are literals or equalities of two calls. PARALLEL PLAN: every test is
independent (`pytest -n <cores>`)."""
import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402

X = [[1.0, 0.3], [0.0, -0.2], [2.0, 0.5], [0.5, 0.1], [1.5, -0.4], [0.2, 0.0], [1.1, 0.8], [0.7, -0.6]]
T = [5.0, 3.0, 6.0, 2.0, 4.0, 8.0, 7.0, 1.0]
E = [1, 1, 0, 1, 1, 0, 1, 1]
TIMELINE = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]  # the distinct durations, ascending


def _gpu_installation():
    return ml.column()["device"] != "cpu"


def _words(a):
    return np.ascontiguousarray(np.asarray(a, dtype=np.float64)).view(np.uint64).tobytes()


def test_defaults_and_parameters():
    c = ml.CoxPHFitter()
    assert (c.alpha, c.baseline_estimation_method, c.penalizer, c.strata, c.l1_ratio) == (0.05, "breslow", 0.0, None, 0.0)
    assert (c.n_baseline_knots, c.knots, c.breakpoints, c.ties, c.device) == (None, None, None, "efron", None)


def test_fit_attributes():
    c = ml.CoxPHFitter().fit(X, T, E)
    assert c.fit(X, T, E) is c
    for name in ("params_", "hazard_ratios_", "standard_errors_", "norm_mean_", "norm_std_", "score_"):
        a = np.asarray(getattr(c, name))
        assert a.shape == (2,) and a.dtype == np.float64, name
    assert np.asarray(c.variance_matrix_).shape == (2, 2)
    assert np.asarray(c.confidence_intervals_).shape == (2, 2)
    assert set(c.summary) >= {"coef", "exp(coef)", "se(coef)", "z", "p", "coef lower 95%", "coef upper 95%"}
    u = np.asarray(c.baseline_timeline_)
    assert u.tolist() == TIMELINE
    assert np.asarray(c.baseline_hazard_).shape == u.shape
    cum = np.asarray(c.baseline_cumulative_hazard_).reshape(-1).tolist()
    assert all(cum[i + 1] >= cum[i] for i in range(len(cum) - 1))
    assert np.asarray(c.baseline_survival_).shape == np.asarray(c.baseline_cumulative_hazard_).shape
    assert 0.0 <= c.concordance_index_ <= 1.0
    assert c.converged_ is True and c.iterations_ >= 1
    assert c.log_likelihood_ >= c.log_likelihood_null_
    assert c.n_samples_ == 8 and c.n_features_in_ == 2 and c.n_events_ == 6
    assert c.AIC_partial_ == -2 * c.log_likelihood_ + 4


def test_predictions_forms():
    c = ml.CoxPHFitter().fit(X, T, E)
    s = np.asarray(c.predict_survival_function(X))
    assert s.shape == (len(TIMELINE), 8)
    s2 = np.asarray(c.predict_survival_function(X, times=[0.5, 4.5]))
    assert s2.shape == (2, 8)
    assert s2[0].tobytes() == s[0].tobytes()  # clamped to the first time below it
    on_grid = np.asarray(c.predict_survival_function(X, times=TIMELINE))
    assert on_grid.tobytes() == s.tobytes()
    assert np.asarray(c.predict_cumulative_hazard(X)).shape == (len(TIMELINE), 8)
    assert np.asarray(c.predict_partial_hazard(X)).shape == (8,)
    assert np.asarray(c.predict_log_partial_hazard(X)).shape == (8,)
    assert np.asarray(c.predict_median(X)).shape == (8,)
    assert np.asarray(c.predict_percentile(X, p=0.9)).shape == (8,)
    assert np.asarray(c.predict_expectation(X)).shape == (8,)
    r = c.log_likelihood_ratio_test()
    assert r.degrees_of_freedom == 2 and 0.0 <= r.p_value <= 1.0
    assert r.test_statistic == pytest.approx(2 * (c.log_likelihood_ - c.log_likelihood_null_))


def test_options_strata_weights_robust():
    g = ["a", "b"] * 4
    c = ml.CoxPHFitter(penalizer=0.1, l1_ratio=0.5, ties="breslow").fit(
        X, T, E, strata=g, weights=[1, 2, 1, 1, 2, 1, 1, 1], robust=True, fit_options={"max_steps": 50})
    assert list(c.strata_) == ["a", "b"]
    assert np.asarray(c.baseline_hazard_).shape == (len(TIMELINE), 2)
    assert np.asarray(c.predict_survival_function(X, strata=g)).shape[1] == 8
    with pytest.raises(ValueError):
        c.predict_partial_hazard(X, strata=["z"] * 8)
    ml.CoxPHFitter().fit(X, T, E, cluster=[0, 0, 1, 1, 2, 2, 3, 3])


def test_refusals():
    with pytest.raises(ValueError, match="breslow"):
        ml.CoxPHFitter(baseline_estimation_method="spline").fit(X, T, E)
    with pytest.raises(ValueError, match="ties"):
        ml.CoxPHFitter(ties="exact").fit(X, T, E)
    with pytest.raises(ValueError, match="before its duration"):
        ml.CoxPHFitter().fit(X, T, E, entry=T)
    with pytest.raises(ValueError, match="entry has"):
        ml.CoxPHFitter().fit(X, T, E, entry=[0.0] * 7)
    with pytest.raises(ValueError, match="constructor and to fit"):
        ml.CoxPHFitter(strata=[0, 1] * 4).fit(X, T, E, strata=[0, 1] * 4)
    with pytest.raises(TypeError, match="batch_mode"):
        ml.CoxPHFitter().fit(X, T, E, batch_mode="yes")
    with pytest.raises(ValueError, match="show_progress"):
        ml.CoxPHFitter().fit(X, T, E, show_progress=True)
    with pytest.raises(ValueError, match="constant"):
        ml.CoxPHFitter().fit([[1.0, 0.0]] * 8, T, E)
    with pytest.raises(ValueError, match="0 and 1"):
        ml.CoxPHFitter().fit(X, T, [2] * 8)
    with pytest.raises(ValueError, match="fit_options"):
        ml.CoxPHFitter().fit(X, T, E, fit_options={"tolerance": 1})
    with pytest.raises(ValueError, match="not fitted"):
        ml.CoxPHFitter().predict_partial_hazard(X)


def test_concordance_forms():
    assert ml.concordance_index([1, 2, 3, 4], [1, 2, 3, 4]) == 1.0
    assert ml.concordance_index([1, 2, 3, 4], [4, 3, 2, 1]) == 0.0
    assert ml.concordance_index([1, 2, 3], [1, 1, 1]) == 0.5
    out = ml.concordance_index_censored([True, True, False], [1.0, 2.0, 3.0], [3.0, 2.0, 1.0])
    assert tuple(out) == (1.0, 3, 0, 0, 0)
    out = ml.concordance_index_censored(np.array([True, False]), [1.0, 1.0], [2.0, 1.0])
    assert out[0] == 1.0 and out[4] == 1  # a censoring at an event's time is comparable


def test_ipcw_auc_brier():
    train = (np.array([1, 0, 1, 0, 1, 1], dtype=bool), np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]))
    test = (np.array([1, 1, 0, 1], dtype=bool), np.array([1.5, 2.5, 3.5, 4.5]))
    risk = np.array([4.0, 3.0, 2.0, 1.0])
    out = ml.concordance_index_ipcw(train, test, risk)
    assert len(out) == 5 and out[0] == 1.0
    auc, mean_auc = ml.cumulative_dynamic_auc(train, test, risk, [2.0, 3.0])
    assert np.asarray(auc).shape == (2,) and 0.0 <= mean_auc <= 1.0
    surv = np.full((4, 2), 0.5)
    times, scores = ml.brier_score(train, test, surv, [2.0, 3.0])
    assert np.asarray(times).tolist() == [2.0, 3.0]
    assert np.asarray(scores).shape == (2,)
    assert ml.integrated_brier_score(train, test, surv, [2.0, 3.0]) >= 0.0
    with pytest.raises(ValueError, match="follow-up"):
        ml.brier_score(train, test, surv, [0.5, 3.0])
    with pytest.raises(ValueError, match="two time points"):
        ml.integrated_brier_score(train, test, surv[:, :1], [2.0])
    if not _gpu_installation():
        with pytest.raises(ValueError, match="CPU only"):
            ml.concordance_index_ipcw(train, test, risk, device="gpu")


def test_entry_strata_spellings_batch_mode():
    plain = ml.CoxPHFitter().fit(X, T, E)
    zero = ml.CoxPHFitter().fit(X, T, E, entry=[0.0] * 8)
    assert _words(zero.params_) == _words(plain.params_)
    assert zero.log_likelihood_ == plain.log_likelihood_
    late = ml.CoxPHFitter().fit(X, T, E, entry=[0.0, 0.0, 3.0, 0.0, 2.0, 0.0, 0.0, 0.0])
    assert late.log_likelihood_ != plain.log_likelihood_  # the late entrants leave the early risk sets
    g = ["a", "b"] * 4
    by_fit = ml.CoxPHFitter().fit(X, T, E, strata=g)
    by_ctor = ml.CoxPHFitter(strata=g).fit(X, T, E)
    assert _words(by_ctor.params_) == _words(by_fit.params_)
    assert list(by_ctor.strata_) == list(by_fit.strata_) == ["a", "b"]
    fixed = ml.CoxPHFitter().fit(X, T, E, batch_mode=True)
    assert _words(fixed.params_) == _words(plain.params_)


def test_devices():
    train = (np.array([1, 0, 1, 0, 1, 1], dtype=bool), np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]))
    test = (np.array([1, 1, 0, 1], dtype=bool), np.array([1.5, 2.5, 3.5, 4.5]))
    risk = np.array([4.0, 3.0, 2.0, 1.0])
    if not _gpu_installation():
        with pytest.raises(ValueError, match="CPU only"):
            ml.CoxPHFitter(device="gpu").fit(X, T, E)
        with pytest.raises(ValueError, match="CPU only"):
            ml.concordance_index([1, 2, 3], [1, 2, 3], device="gpu")
        return
    cpu = ml.CoxPHFitter(device="cpu").fit(X, T, E, strata=["a", "b"] * 4, robust=True)
    gpu = ml.CoxPHFitter(device="gpu").fit(X, T, E, strata=["a", "b"] * 4, robust=True)
    for name in ("params_", "variance_matrix_", "baseline_cumulative_hazard_", "score_"):  # driver-loop: fields
        assert _words(getattr(gpu, name)) == _words(getattr(cpu, name)), name
    assert gpu.log_likelihood_ == cpu.log_likelihood_ and gpu.concordance_index_ == cpu.concordance_index_
    assert (_words(gpu.predict_survival_function(X, strata=["a", "b"] * 4))
            == _words(cpu.predict_survival_function(X, strata=["a", "b"] * 4)))
    assert (ml.concordance_index_ipcw(train, test, risk, device="gpu")
            == ml.concordance_index_ipcw(train, test, risk, device="cpu"))
    a_gpu, m_gpu = ml.cumulative_dynamic_auc(train, test, risk, [2.0, 3.0], device="gpu")
    a_cpu, m_cpu = ml.cumulative_dynamic_auc(train, test, risk, [2.0, 3.0], device="cpu")
    assert _words(a_gpu) == _words(a_cpu)
    assert m_gpu == m_cpu
