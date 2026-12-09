# SPDX-License-Identifier: Apache-2.0
"""KaplanMeierFitter, logrank_test, multivariate_logrank_test and the survx estimators (AalenJohansenFitter,
FineGrayFitter, CauseSpecificCoxFitter, the four AFT fitters) at the Python boundary: what the old package's
bindings/mojolearn/tests/test_survival.py and test_survx_boundary.py (last at e8b04101e1^) checked there and no current
file did (audit parity-tests E, chunk 5): the constructor defaults, the fitted attributes' shapes, dtypes and labels,
the reads (interpolated, cumulative density), the timeline / weights / alpha / band-transform arguments, the refusals
by name with their exception class, the result objects of the log-rank tests (text group labels included), the
prediction shapes and their invariants, and the public module. The hand-computed values themselves (Kaplan-Meier with
Greenwood, left truncation, the log-rank statistics, Aalen-Johansen, the Fine-Gray rows, the AFT closed forms, the
cause-specific incidence) are the native checks src/checks/native_tests/survival_check.mojo and
src/survx/checks/survx_checks.mojo; the device rules are the conformance replay. The few values asserted here are the
old tests' hand-computed fixtures. No reference answer is computed: NumPy lays out inputs only. PARALLEL PLAN: every
test is independent (`pytest -n <cores>`)."""
import math

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402

survx = ml.survx
COLUMN = ml.column()

DUR = [1, 2, 2, 3, 5]
EV = [1, 1, 0, 1, 0]


def _a(x):
    return np.asarray(x)


def _close(got, want, rtol, atol=0.0):
    got = np.asarray(got, np.float64).ravel()
    want = np.asarray(want, np.float64).ravel()
    assert got.shape == want.shape, (got.shape, want.shape)
    assert np.all(np.abs(got - want) <= atol + rtol * np.abs(want)), (got, want)


# ---- test_survival.py ---------------------------------------------------------------------------------------------


def test_km_defaults():
    km = ml.KaplanMeierFitter()
    assert km.alpha == 0.05 and km.label is None and km.ci_transform == "log-log" and km.device is None


def test_km_fit_attributes():
    km = ml.KaplanMeierFitter().fit(DUR, EV)
    assert km.fit(DUR, EV) is km
    _close(km.timeline_, [0.0, 1.0, 2.0, 3.0, 5.0], 0.0)
    _close(km.survival_function_, [1.0, 0.8, 0.6, 0.3, 0.3], 1e-13)
    _close(km.cumulative_density_, [0.0, 0.2, 0.4, 0.7, 0.7], 1e-13, 1e-15)
    _close(km.variance_, [0.0, 0.05, 0.05 + 1 / 12, 19 / 30, 19 / 30], 1e-13)
    ci = _a(km.confidence_interval_)
    assert ci.shape == (5, 2) and ci.dtype == np.float64
    assert ci[0, 0] == 1.0 and ci[0, 1] == 1.0
    assert np.all(ci[1:, 0] < _a(km.survival_function_).ravel()[1:])
    table = _a(km.event_table_)
    assert table.shape == (5, 6)
    _close(table[:, 5], [5, 5, 4, 2, 1], 0.0)  # at risk
    _close(table[:, 3], [0, 0, 1, 0, 1], 0.0)  # censored
    assert km.median_survival_time_ == 3.0
    assert _a(km.median_confidence_interval_).shape == (2,)
    assert km.alpha_ == 0.05 and km.label_ == "KM_estimate" and km.n_samples_ == 5


def test_km_reads():
    km = ml.KaplanMeierFitter().fit(DUR, EV)
    assert abs(float(km.survival_function_at_times(2.5)) - 0.6) <= 0.6 * 1e-13
    assert isinstance(km.predict(0.5), float)
    _close(km.survival_function_at_times([0.5, 2.5, 10]), [1.0, 0.6, 0.3], 1e-13)
    # interpolated between the steps at 1 (0.8) and 2 (0.6)
    assert abs(float(km.survival_function_at_times(1.5, interpolate=True)) - 0.7) <= 0.7 * 1e-13
    assert abs(float(km.cumulative_density_at_times(2.5)) - 0.4) <= 0.4 * 1e-13
    assert km.percentile(0.7) == 2.0
    assert math.isinf(km.percentile(0.2))
    _close(km.at_risk_counts([2.0]), [[2.0, 1.0, 2.0]], 0.0)


def test_km_timeline_weights_alpha_transforms():
    km = ml.KaplanMeierFitter().fit(DUR, EV, timeline=[4.0, 0.0, 2.5])
    _close(km.timeline_, [0.0, 2.5, 4.0], 0.0)
    _close(km.survival_function_, [1.0, 0.6, 0.3], 1e-13)
    # a weight of 2 is the subject written twice
    w = ml.KaplanMeierFitter().fit([1, 2, 3], [1, 1, 0], weights=[2.0, 1.0, 1.0])
    u = ml.KaplanMeierFitter().fit([1, 1, 2, 3], [1, 1, 1, 0])
    _close(w.survival_function_, _a(u.survival_function_), 1e-14)
    narrow = _a(ml.KaplanMeierFitter(alpha=0.5).fit(DUR, EV).confidence_interval_)
    wide = _a(ml.KaplanMeierFitter().fit(DUR, EV, alpha=0.05).confidence_interval_)
    assert np.all(narrow[1:, 0] >= wide[1:, 0])
    for transform in ("log", "plain"):
        ci = _a(ml.KaplanMeierFitter(ci_transform=transform).fit(DUR, EV).confidence_interval_)
        assert np.all((ci >= 0.0) & (ci <= 1.0)), transform


@pytest.mark.parametrize("call, words", [
    (lambda: ml.KaplanMeierFitter().fit([1.0, float("nan")]), "finite"),
    (lambda: ml.KaplanMeierFitter().fit([1, 2], [1]), "event_observed"),
    (lambda: ml.KaplanMeierFitter().fit([1, 2], weights=[1.0, -1.0]), "positive"),
    (lambda: ml.KaplanMeierFitter().fit([1, 2], entry=[0, 3]), "entry"),
    (lambda: ml.KaplanMeierFitter(ci_transform="logit").fit([1, 2]), "ci_transform"),
    (lambda: ml.KaplanMeierFitter(alpha=1.5).fit([1, 2]), "alpha"),
    (lambda: ml.KaplanMeierFitter().fit([[1, 2], [3, 4]]), "one-dimensional"),
    (lambda: ml.KaplanMeierFitter().percentile(0.5), "not fitted"),
    (lambda: ml.multivariate_logrank_test([1, 2], [0, 0]), "two different"),
    (lambda: ml.logrank_test([1, 2], [3, 4], weightings="gehan"), "weightings"),
    (lambda: ml.logrank_test([1, 2], [3, 4], weightings="fleming-harrington"), "p and q"),
    (lambda: ml.logrank_test([1, 2], [3, 4], t_0=-2), "t_0"),
])
def test_survival_refusals(call, words):
    with pytest.raises(ValueError, match=words):
        call()


@pytest.mark.skipif(COLUMN["device"] != "cpu", reason="device='gpu' is refused on a CPU-only installation")
def test_logrank_gpu_refused_on_a_cpu_only_installation():
    with pytest.raises(ValueError):
        ml.logrank_test([1, 3], [2, 4], device="gpu")


def test_logrank_result_objects():
    r = ml.logrank_test([1, 3], [2, 4])
    assert abs(r.test_statistic - 8 / 13) <= 8 / 13 * 1e-13
    assert r.degrees_of_freedom == 1 and r.test_name == "logrank_test" and r.null_distribution == "chi squared"
    assert 0.0 < r.p_value < 1.0
    assert abs(ml.logrank_test([1, 3], [2, 4], weightings="wilcoxon").test_statistic - 4 / 7) <= 4 / 7 * 1e-13
    assert abs(ml.logrank_test([1, 3], [2, 4], weightings="peto").test_statistic - 4 / 7) <= 4 / 7 * 1e-13
    fh = ml.logrank_test([1, 3], [2, 4], weightings="fleming-harrington", p=1, q=0)
    assert abs(fh.test_statistic - 4 / 7) <= 4 / 7 * 1e-13
    # text group labels go to the core as they are
    k = ml.multivariate_logrank_test([1, 2, 3], ["a", "b", "c"])
    assert abs(k.test_statistic - 2.6) <= 2.6 * 1e-13 and k.degrees_of_freedom == 2 and k.n_groups == 3
    assert abs(k.p_value - math.exp(-1.3)) <= math.exp(-1.3) * 1e-12
    two = ml.multivariate_logrank_test([1, 3, 2, 4], [0, 0, 1, 1])
    assert abs(two.test_statistic - 8 / 13) <= 8 / 13 * 1e-13


# ---- test_survx_boundary.py ---------------------------------------------------------------------------------------

DUR4 = [1.0, 2.0, 3.0, 4.0]
CODES = [1, 2, 1, 0]
X6 = [[0.1], [0.7], [0.3], [0.9], [0.5], [0.2]]
DUR6 = [2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
CODES6 = [1, 2, 1, 0, 1, 2]
# CAUSE-SPECIFIC INCIDENCE worked from the definition (the old test's derivation, kept): six pairs x = +1 / -1 sharing
# duration and code (durations 1..6, codes 1, 2, 0, 1, 2, 0): beta = 0 is THE maximum, the Breslow hazard deaths / at
# risk, S(t) = exp(-1/6), exp(-11/30), exp(-11/30), exp(-7/10), exp(-6/5), exp(-6/5); CIF_1 = 1 - exp(-1/6) (t = 1..3),
# then + exp(-11/30) - exp(-7/10); CIF_2 = 0 (t = 1), exp(-1/6) - exp(-11/30) (t = 2..4), then + exp(-7/10) - exp(-6/5)
XCS = [[1.0], [-1.0]] * 6
DURCS = [t for t in (1.0, 2.0, 3.0, 4.0, 5.0, 6.0) for _ in range(2)]
CODESCS = [c for c in (1, 2, 0, 1, 2, 0) for _ in range(2)]
TIMESCS = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
CIF1CS = [0.15351827510938587] * 3 + [0.34997359140441786] * 3
CIF2CS = [0.0] + [0.1534411048041726] * 3 + [0.34883219668338] * 2
SURVCS = [0.8464817248906141, 0.6930406200864415, 0.6930406200864415, 0.4965853037914095, 0.30119421191220214,
          0.30119421191220214]
AFT = (survx.WeibullAFTFitter, survx.ExponentialAFTFitter, survx.LogNormalAFTFitter, survx.LogLogisticAFTFitter)


def test_survx_defaults():
    aj = survx.AalenJohansenFitter()
    assert aj.alpha == 0.05 and aj.jitter_level == 0.0001 and aj.seed is None and aj.calculate_variance is True
    assert aj.device is None
    fg = survx.FineGrayFitter()
    assert fg.penalizer == 0.0 and fg.l1_ratio == 0.0 and fg.ties == "breslow" and fg.alpha == 0.05
    assert survx.CauseSpecificCoxFitter().ties == "efron"
    for cls in AFT:
        m = cls()
        assert m.alpha == 0.05 and m.penalizer == 0.0 and m.l1_ratio == 0.0 and m.fit_intercept is True
        assert m.model_ancillary is False and m.device is None


def test_aj_fit_attributes():
    aj = survx.AalenJohansenFitter().fit(DUR4, CODES, event_of_interest=1)
    _close(aj.timeline_, [0.0, 1.0, 2.0, 3.0, 4.0], 0.0)
    _close(aj.cumulative_density_, [0.0, 0.25, 0.25, 0.5, 0.5], 1e-14, 1e-15)
    var = _a(aj.variance_)
    assert var.dtype == np.float64 and var.shape == (5,)
    ci = _a(aj.confidence_interval_)
    assert ci.shape == (5, 2) and ci[1, 0] < 0.25 < ci[1, 1]
    table = _a(aj.event_table_)
    assert table.shape == (5, 7)
    _close(table[:, 6], [4, 4, 3, 2, 1], 0.0)  # at risk
    _close(table[:, 3], [0, 1, 0, 1, 0], 0.0)  # events of cause 1
    assert aj.event_of_interest_ == 1 and aj.label_ == "AJ_estimate" and aj.n_samples_ == 4
    assert abs(float(aj.cumulative_density_at_times(2.5)) - 0.25) <= 0.25 * 1e-14
    _close(aj.cumulative_density_at_times([0.5, 10.0]), [0.0, 0.5], 0.0, 1e-15)


def test_aj_without_variance():
    aj = survx.AalenJohansenFitter(calculate_variance=False).fit(DUR4, CODES, 2, timeline=[4.0, 0.0, 2.5])
    _close(aj.timeline_, [0.0, 2.5, 4.0], 0.0)
    assert not hasattr(aj, "variance_") and not hasattr(aj, "confidence_interval_")


def test_aj_refusals():
    with pytest.raises(ValueError, match="event_of_interest"):
        survx.AalenJohansenFitter().fit(DUR4, CODES, event_of_interest=3)
    with pytest.raises(ValueError, match="whole numbers"):
        survx.AalenJohansenFitter().fit(DUR4, [1, 0.5, 1, 0], event_of_interest=1)
    with pytest.raises(ValueError, match="whole numbers"):
        survx.AalenJohansenFitter().fit(DUR4, [1, -1, 1, 0], event_of_interest=1)
    with pytest.raises(ValueError):
        survx.AalenJohansenFitter().fit(DUR4, CODES[:3], event_of_interest=1)
    with pytest.raises(ValueError):
        survx.AalenJohansenFitter().fit(DUR4, CODES, event_of_interest=1, weights=[1, 0, 1, 1])
    with pytest.raises(ValueError, match="not fitted"):
        survx.AalenJohansenFitter().cumulative_density_at_times(1.0)


def test_finegray_fit_and_predict():
    fg = survx.FineGrayFitter().fit(X6, DUR6, CODES6, event_of_interest=1)
    assert fg.fit(X6, DUR6, CODES6, event_of_interest=1) is fg
    assert _a(fg.params_).shape == (1,) and _a(fg.params_).dtype == np.float64
    assert _a(fg.variance_matrix_).shape == (1, 1)
    assert fg.n_samples_ == 6 and fg.n_rows_ >= 6 and fg.event_of_interest_ == 1
    assert not hasattr(fg, "concordance_index_")
    cif = _a(fg.predict_cumulative_incidence(X6[:2], times=[1.0, 7.0, 3.0]))
    assert cif.shape == (3, 2)
    assert np.all(cif >= 0.0) and np.all(cif <= 1.0)
    assert np.all(cif[0] <= cif[1]) and np.all(cif[1] <= cif[2])  # times sorted ascending, a non-decreasing curve


def test_finegray_refusals():
    with pytest.raises(ValueError, match="positive"):
        survx.FineGrayFitter().fit(X6, [0.0] + DUR6[1:], CODES6, event_of_interest=1)
    with pytest.raises(ValueError, match="event_of_interest"):
        survx.FineGrayFitter().fit(X6, DUR6, CODES6, event_of_interest=5)
    with pytest.raises(ValueError, match="FineGrayFitter"):
        survx.FineGrayFitter().fit([[1.0]] * 6, DUR6, CODES6, event_of_interest=1)  # a constant covariate
    with pytest.raises(ValueError, match="not fitted"):
        survx.FineGrayFitter().predict_cumulative_incidence(X6)


def test_cause_specific_fit_at_the_zero_score():
    cs = survx.CauseSpecificCoxFitter().fit(XCS, DURCS, CODESCS)
    _close(cs.causes_, [1.0, 2.0], 0.0)
    assert _a(cs.params_).shape == (2, 1) and _a(cs.standard_errors_).shape == (2, 1)
    assert np.all(np.abs(_a(cs.params_)) < 1e-9)  # the score is zero at beta = 0 (see XCS)
    assert len(cs.fitters_) == 2
    cif1 = _a(cs.predict_cumulative_incidence(XCS[:2], times=TIMESCS, event_of_interest=1))
    cif2 = _a(cs.predict_cumulative_incidence(XCS[:2], times=TIMESCS, event_of_interest=2))
    assert cif1.shape == cif2.shape == (6, 2)
    for j in range(2):  # both subjects: beta = 0
        _close(cif1[:, j], CIF1CS, 1e-9, 1e-12)
        _close(cif2[:, j], CIF2CS, 1e-9, 1e-12)
        _close(cif1[:, j] + cif2[:, j] + np.asarray(SURVCS), np.ones(6), 0.0, 1e-12)
    both = _a(cs.predict_cumulative_incidence(XCS[:2], times=TIMESCS))
    assert both.shape == (2, 6, 2)
    assert both[0].tobytes() == np.ascontiguousarray(cif1).tobytes()
    assert both[1].tobytes() == np.ascontiguousarray(cif2).tobytes()
    with pytest.raises(ValueError, match="event_of_interest"):
        cs.predict_cumulative_incidence(XCS[:2], event_of_interest=7)
    with pytest.raises(ValueError, match="no event"):
        survx.CauseSpecificCoxFitter().fit(X6, DUR6, [0] * 6)


@pytest.mark.parametrize("cls,n_params", [(survx.WeibullAFTFitter, 3), (survx.ExponentialAFTFitter, 2),
                                          (survx.LogNormalAFTFitter, 3), (survx.LogLogisticAFTFitter, 3)])
def test_aft_fit_attributes(cls, n_params):
    m = cls().fit(X6, DUR6, [1, 1, 0, 1, 1, 0])
    params = _a(m.params_)
    assert params.shape == (n_params,) and params.dtype == np.float64
    assert _a(m.variance_matrix_).shape == (n_params, n_params)
    assert _a(m.confidence_intervals_).shape == (n_params, 2)
    assert len(m.param_names_) == n_params
    assert _a(m.summary).shape[0] == n_params
    assert m.converged_ is True and m.n_samples_ == 6 and m.n_features_in_ == 1
    assert abs(m.AIC_ - (-2.0 * m.log_likelihood_ + 2.0 * n_params)) <= 1e-6 * max(1.0, abs(m.AIC_))
    s = _a(m.predict_survival_function(X6[:2], times=[1.0, 3.0]))
    assert s.shape == (2, 2) and np.all((0.0 < s) & (s <= 1.0))
    h = _a(m.predict_cumulative_hazard(X6[:2], times=[1.0, 3.0]))
    assert h.shape == (2, 2) and np.all(h >= 0.0) and np.all(h[0] <= h[1])  # non-decreasing in time
    assert _a(m.predict_median(X6[:2])).shape == (2,)
    assert _a(m.predict_expectation(X6[:2])).shape == (2,)


def test_aft_refusals():
    with pytest.raises(ValueError, match="positive"):
        survx.WeibullAFTFitter().fit(X6, [0.0] + DUR6[1:])
    with pytest.raises(ValueError, match="l1_ratio"):
        survx.WeibullAFTFitter(l1_ratio=0.5).fit(X6, DUR6)
    with pytest.raises(ValueError, match="fit_intercept"):
        survx.WeibullAFTFitter(fit_intercept=False).fit(X6, DUR6)
    with pytest.raises(ValueError, match="model_ancillary"):
        survx.LogNormalAFTFitter(model_ancillary=True).fit(X6, DUR6)
    with pytest.raises(ValueError, match="ancillary"):
        survx.WeibullAFTFitter().fit(X6, DUR6, ancillary=True)
    with pytest.raises(ValueError, match="initial_point"):
        survx.WeibullAFTFitter().fit(X6, DUR6, initial_point=[0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="0 and 1"):
        survx.WeibullAFTFitter().fit(X6, DUR6, [2, 1, 1, 1, 1, 1])
    with pytest.raises(TypeError, match="fit_options"):
        survx.WeibullAFTFitter().fit(X6, DUR6, fit_options=[1])
    with pytest.raises(ValueError, match="fit_options"):
        survx.WeibullAFTFitter().fit(X6, DUR6, fit_options={"step": 1.0})
    m = survx.WeibullAFTFitter().fit(X6, DUR6)
    with pytest.raises(ValueError, match="columns"):
        m.predict_median([[0.1, 0.2]])
    with pytest.raises(ValueError, match=r"\(0, 1\)"):
        m.predict_percentile(X6, p=1.0)
    with pytest.raises(ValueError, match="not fitted"):
        survx.WeibullAFTFitter().predict_median(X6)


def test_survx_public_names_reach_the_module():
    for name in ("AalenJohansenFitter", "FineGrayFitter", "CauseSpecificCoxFitter", "WeibullAFTFitter",
                 "ExponentialAFTFitter", "LogNormalAFTFitter", "LogLogisticAFTFitter"):
        assert name in survx.__all__, name
        assert getattr(survx, name) is getattr(ml, name), name
