# SPDX-License-Identifier: Apache-2.0
"""mojolearn.survx at the Python API boundary (lane nf-survx, 2026-12-01): constructor parameters, admission and
refusals, the attributes and objects returned. Expected values are hand-computed fixtures (the cases of
survx/checks/survx_checks.mojo, which checks the kernels); no reference is computed with NumPy math here."""
import numpy as np
import pytest

import mojolearn
from mojolearn import survx

DUR = [1.0, 2.0, 3.0, 4.0]
CODES = [1, 2, 1, 0]
X6 = [[0.1], [0.7], [0.3], [0.9], [0.5], [0.2]]
DUR6 = [2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
CODES6 = [1, 2, 1, 0, 1, 2]
# CAUSE-SPECIFIC INCIDENCE, worked from the definition, not from our output: the Aalen-Johansen estimate with each
# step's transition the exponential of its hazard matrix (R survival `survfit.coxphms`, stype 2): at a baseline time
# with all-cause step A the event-free probability S falls by exp(-A) and the 1 - exp(-A) that leaves is shared by
# cause in proportion to its step. Six pairs of subjects, x = +1 and x = -1 in each pair, the pair sharing its
# duration and code: durations 1..6, codes 1, 2, 0, 1, 2, 0. Every risk set holds whole pairs and every tied death is
# a pair, so each cause's partial-likelihood score is exactly zero at beta = 0 (Efron or Breslow), and the partial
# likelihood is strictly concave (x varies in every risk set): beta = 0 is THE maximum, the value a correct fit must
# return, not an assumption about ours (the test asserts it). The Breslow hazard is then deaths / at risk: at risk
# 12, 10, 8, 6, 4, 2 at t = 1..6; cause 1: 2/12 at t = 1, 2/6 at t = 4; cause 2: 2/10 at t = 2, 2/4 at t = 5. Each
# step holds one cause, so its share is 1: S(t) = exp(-1/6), exp(-11/30), exp(-11/30), exp(-7/10), exp(-6/5),
# exp(-6/5); CIF_1 = 1 - exp(-1/6) (t = 1..3), then + exp(-11/30) - exp(-7/10) (t >= 4); CIF_2 = 0 (t = 1), then
# exp(-1/6) - exp(-11/30) (t = 2..4), then + exp(-7/10) - exp(-6/5) (t >= 5); CIF_1 + CIF_2 = 1 - S at every time.
# The decimals below are those closed forms in float64.
XCS = [[1.0], [-1.0]] * 6
DURCS = [t for t in (1.0, 2.0, 3.0, 4.0, 5.0, 6.0) for _ in range(2)]
CODESCS = [c for c in (1, 2, 0, 1, 2, 0) for _ in range(2)]
TIMESCS = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
CIF1CS = [0.15351827510938587] * 3 + [0.34997359140441786] * 3
CIF2CS = [0.0] + [0.1534411048041726] * 3 + [0.34883219668338] * 2
SURVCS = [0.8464817248906141, 0.6930406200864415, 0.6930406200864415, 0.4965853037914095, 0.30119421191220214,
          0.30119421191220214]


def test_defaults():
    aj = survx.AalenJohansenFitter()
    assert aj.alpha == 0.05 and aj.jitter_level == 0.0001 and aj.seed is None and aj.calculate_variance is True
    assert aj.device is None
    fg = survx.FineGrayFitter()
    assert fg.penalizer == 0.0 and fg.l1_ratio == 0.0 and fg.ties == "breslow" and fg.alpha == 0.05
    cs = survx.CauseSpecificCoxFitter()
    assert cs.ties == "efron"
    for cls in (survx.WeibullAFTFitter, survx.ExponentialAFTFitter, survx.LogNormalAFTFitter,
                survx.LogLogisticAFTFitter):
        m = cls()
        assert m.alpha == 0.05 and m.penalizer == 0.0 and m.l1_ratio == 0.0 and m.fit_intercept is True
        assert m.model_ancillary is False and m.device is None


def test_aj_fit_attributes():
    aj = survx.AalenJohansenFitter().fit(DUR, CODES, event_of_interest=1)
    np.testing.assert_array_equal(np.asarray(aj.timeline_), [0.0, 1.0, 2.0, 3.0, 4.0])
    np.testing.assert_allclose(np.asarray(aj.cumulative_density_), [0.0, 0.25, 0.25, 0.5, 0.5], rtol=1e-14, atol=1e-15)
    var = np.asarray(aj.variance_)
    assert var.dtype == np.float64 and var.shape == (5,)
    assert var[1] == pytest.approx(3 / 64, rel=1e-12) and var[3] == pytest.approx(1 / 16, rel=1e-12)
    ci = np.asarray(aj.confidence_interval_)
    assert ci.shape == (5, 2) and ci[1, 0] < 0.25 < ci[1, 1]
    table = np.asarray(aj.event_table_)
    assert table.shape == (5, 7)
    np.testing.assert_array_equal(table[:, 6], [4, 4, 3, 2, 1])  # at risk
    np.testing.assert_array_equal(table[:, 3], [0, 1, 0, 1, 0])  # events of cause 1
    assert aj.event_of_interest_ == 1 and aj.label_ == "AJ_estimate" and aj.n_samples_ == 4
    assert aj.cumulative_density_at_times(2.5) == pytest.approx(0.25, rel=1e-14)
    np.testing.assert_allclose(np.asarray(aj.cumulative_density_at_times([0.5, 10.0])), [0.0, 0.5], atol=1e-15)


def test_aj_no_variance_and_timeline():
    aj = survx.AalenJohansenFitter(calculate_variance=False).fit(DUR, CODES, 2, timeline=[4.0, 0.0, 2.5])
    np.testing.assert_array_equal(np.asarray(aj.timeline_), [0.0, 2.5, 4.0])
    assert not hasattr(aj, "variance_") and not hasattr(aj, "confidence_interval_")


def test_aj_refusals():
    with pytest.raises(ValueError, match="event_of_interest"):
        survx.AalenJohansenFitter().fit(DUR, CODES, event_of_interest=3)
    with pytest.raises(ValueError, match="whole numbers"):
        survx.AalenJohansenFitter().fit(DUR, [1, 0.5, 1, 0], event_of_interest=1)
    with pytest.raises(ValueError, match="whole numbers"):
        survx.AalenJohansenFitter().fit(DUR, [1, -1, 1, 0], event_of_interest=1)
    with pytest.raises(ValueError):
        survx.AalenJohansenFitter().fit(DUR, CODES[:3], event_of_interest=1)
    with pytest.raises(ValueError):
        survx.AalenJohansenFitter().fit(DUR, CODES, event_of_interest=1, weights=[1, 0, 1, 1])
    if str(mojolearn.vendor()) == "cpu":  # an installation fact: device='gpu' needs a GPU build
        with pytest.raises(ValueError, match="GPU build"):
            survx.AalenJohansenFitter(device="gpu").fit(DUR, CODES, event_of_interest=1)
    else:
        gpu = survx.AalenJohansenFitter(device="gpu").fit(DUR, CODES, event_of_interest=1)
        cpu = survx.AalenJohansenFitter(device="cpu").fit(DUR, CODES, event_of_interest=1)
        assert np.asarray(gpu.cumulative_density_).tobytes() == np.asarray(cpu.cumulative_density_).tobytes()
        assert np.asarray(gpu.event_table_).tobytes() == np.asarray(cpu.event_table_).tobytes()
    with pytest.raises(ValueError, match="not fitted"):
        survx.AalenJohansenFitter().cumulative_density_at_times(1.0)


def test_finegray_fit_and_predict():
    fg = survx.FineGrayFitter().fit(X6, DUR6, CODES6, event_of_interest=1)
    assert fg.fit(X6, DUR6, CODES6, event_of_interest=1) is fg
    assert np.asarray(fg.params_).shape == (1,) and np.asarray(fg.params_).dtype == np.float64
    assert np.asarray(fg.variance_matrix_).shape == (1, 1)
    assert fg.n_samples_ == 6 and fg.n_rows_ >= 6 and fg.event_of_interest_ == 1
    assert not hasattr(fg, "concordance_index_")
    cif = np.asarray(fg.predict_cumulative_incidence(X6[:2], times=[1.0, 7.0, 3.0]))
    assert cif.shape == (3, 2)
    assert np.all(cif >= 0.0) and np.all(cif <= 1.0)
    assert np.all(cif[0] <= cif[1]) and np.all(cif[1] <= cif[2])  # times sorted ascending, a non-decreasing curve


def test_finegray_refusals():
    with pytest.raises(ValueError, match="positive"):
        survx.FineGrayFitter().fit(X6, [0.0] + DUR6[1:], CODES6, event_of_interest=1)
    with pytest.raises(ValueError, match="event_of_interest"):
        survx.FineGrayFitter().fit(X6, DUR6, CODES6, event_of_interest=5)
    if str(mojolearn.vendor()) == "cpu":  # an installation fact: device='gpu' needs a GPU build
        with pytest.raises(ValueError, match="GPU build"):
            survx.FineGrayFitter(device="gpu").fit(X6, DUR6, CODES6, event_of_interest=1)
    else:
        gpu = survx.FineGrayFitter(device="gpu").fit(X6, DUR6, CODES6, event_of_interest=1)
        cpu = survx.FineGrayFitter(device="cpu").fit(X6, DUR6, CODES6, event_of_interest=1)
        assert np.asarray(gpu.params_).tobytes() == np.asarray(cpu.params_).tobytes()
        assert (np.asarray(gpu.predict_cumulative_incidence(X6)).tobytes()
                == np.asarray(cpu.predict_cumulative_incidence(X6)).tobytes())
    with pytest.raises(ValueError, match="FineGrayFitter"):
        survx.FineGrayFitter().fit([[1.0]] * 6, DUR6, CODES6, event_of_interest=1)  # a constant covariate
    with pytest.raises(ValueError, match="not fitted"):
        survx.FineGrayFitter().predict_cumulative_incidence(X6)


def test_cause_specific():
    cs = survx.CauseSpecificCoxFitter().fit(XCS, DURCS, CODESCS)
    np.testing.assert_array_equal(np.asarray(cs.causes_), [1.0, 2.0])
    assert np.asarray(cs.params_).shape == (2, 1) and np.asarray(cs.standard_errors_).shape == (2, 1)
    assert np.all(np.abs(np.asarray(cs.params_)) < 1e-9)  # the score is zero at beta = 0 (see XCS)
    assert set(cs.fitters_) == {1, 2}
    assert cs.fitters_[2].event_of_interest_ == 2
    cif1 = np.asarray(cs.predict_cumulative_incidence(XCS[:2], times=TIMESCS, event_of_interest=1))
    cif2 = np.asarray(cs.predict_cumulative_incidence(XCS[:2], times=TIMESCS, event_of_interest=2))
    assert cif1.shape == cif2.shape == (6, 2)
    for j in range(2):  # both subjects: beta = 0
        np.testing.assert_allclose(cif1[:, j], CIF1CS, rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(cif2[:, j], CIF2CS, rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(cif1[:, j] + cif2[:, j] + np.asarray(SURVCS), 1.0, rtol=0, atol=1e-12)
    assert np.all(cif1 + cif2 <= 1.0 + 1e-12)
    # a fit with nonzero coefficients read at large linear predictors (all-cause steps far past 1): each incidence
    # is in [0, 1] and never decreases in time, and the two sum to at most 1, for every covariate value
    wide = survx.CauseSpecificCoxFitter().fit(X6, DUR6, CODES6)
    assert np.all(np.abs(np.asarray(wide.params_)) > 0.1)
    far = [[-6.0], [-2.0], [0.5], [3.0], [8.0]]
    grid = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 9.0]
    w1 = np.asarray(wide.predict_cumulative_incidence(far, times=grid, event_of_interest=1))
    w2 = np.asarray(wide.predict_cumulative_incidence(far, times=grid, event_of_interest=2))
    assert np.all(np.isfinite(w1)) and np.all(np.isfinite(w2))
    assert np.all(w1 >= 0.0) and np.all(w2 >= 0.0) and np.all(w1 + w2 <= 1.0)
    assert np.all(np.diff(w1, axis=0) >= 0.0) and np.all(np.diff(w2, axis=0) >= 0.0)
    both = np.asarray(cs.predict_cumulative_incidence(XCS[:2], times=TIMESCS))
    assert both.shape == (2, 6, 2)
    np.testing.assert_array_equal(both[0], cif1)
    np.testing.assert_array_equal(both[1], cif2)
    with pytest.raises(ValueError, match="event_of_interest"):
        cs.predict_cumulative_incidence(XCS[:2], event_of_interest=7)
    with pytest.raises(ValueError, match="no event"):
        survx.CauseSpecificCoxFitter().fit(X6, DUR6, [0] * 6)


@pytest.mark.parametrize("cls,n_params", [(survx.WeibullAFTFitter, 3), (survx.ExponentialAFTFitter, 2),
                                          (survx.LogNormalAFTFitter, 3), (survx.LogLogisticAFTFitter, 3)])
def test_aft_fit_attributes(cls, n_params):
    m = cls().fit(X6, DUR6, [1, 1, 0, 1, 1, 0])
    params = np.asarray(m.params_)
    assert params.shape == (n_params,) and params.dtype == np.float64
    assert np.asarray(m.variance_matrix_).shape == (n_params, n_params)
    assert np.asarray(m.confidence_intervals_).shape == (n_params, 2)
    assert len(m.param_names_) == n_params and m.param_names_[1][1] == "Intercept"
    assert set(m.summary) >= {"coef", "exp(coef)", "se(coef)", "z", "p"}
    assert m.converged_ is True and m.n_samples_ == 6 and m.n_features_in_ == 1
    assert m.AIC_ == pytest.approx(-2.0 * m.log_likelihood_ + 2.0 * n_params)
    s = np.asarray(m.predict_survival_function(X6[:2], times=[1.0, 3.0]))
    assert s.shape == (2, 2) and np.all((0.0 < s) & (s <= 1.0))
    h = np.asarray(m.predict_cumulative_hazard(X6[:2], times=[1.0, 3.0]))
    assert h.shape == (2, 2) and np.all(h >= 0.0) and np.all(h[0] <= h[1])  # non-decreasing in time
    assert np.asarray(m.predict_median(X6[:2])).shape == (2,)
    assert np.asarray(m.predict_expectation(X6[:2])).shape == (2,)


def test_aft_exponential_closed_form():
    m = survx.ExponentialAFTFitter().fit(None, [1.0, 2.0, 3.0, 4.0], [1, 1, 0, 1])
    assert float(np.asarray(m.params_)[0]) == pytest.approx(1.2039728043259361, rel=1e-9)  # log(10 / 3)
    assert float(np.asarray(m.variance_matrix_)[0, 0]) == pytest.approx(1.0 / 3.0, rel=1e-6)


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
    if str(mojolearn.vendor()) == "cpu":  # an installation fact: device='gpu' needs a GPU build
        with pytest.raises(ValueError, match="GPU build"):
            survx.WeibullAFTFitter(device="gpu").fit(X6, DUR6)
    else:
        gpu = survx.WeibullAFTFitter(device="gpu").fit(X6, DUR6)
        cpu = survx.WeibullAFTFitter(device="cpu").fit(X6, DUR6)
        assert np.asarray(gpu.params_).tobytes() == np.asarray(cpu.params_).tobytes()
        assert np.asarray(gpu.predict_median(X6)).tobytes() == np.asarray(cpu.predict_median(X6)).tobytes()
    m = survx.WeibullAFTFitter().fit(X6, DUR6)
    with pytest.raises(ValueError, match="columns"):
        m.predict_median([[0.1, 0.2]])
    with pytest.raises(ValueError, match=r"\(0, 1\)"):
        m.predict_percentile(X6, p=1.0)
    with pytest.raises(ValueError, match="not fitted"):
        survx.WeibullAFTFitter().predict_median(X6)


def test_public_names_reach_the_module():
    # the top-level lazy names (survx/REGISTRATION.md) resolve to these classes once registered
    for name in survx.__all__:
        assert getattr(survx, name).__module__ == "mojolearn.survx"
        if hasattr(mojolearn, name):
            assert getattr(mojolearn, name) is getattr(survx, name)
