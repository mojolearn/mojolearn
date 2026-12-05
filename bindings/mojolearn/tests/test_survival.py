# SPDX-License-Identifier: Apache-2.0
"""mojolearn.KaplanMeierFitter, logrank_test and multivariate_logrank_test at the Python API boundary (lane
survival-1, 2026-11-29): parameters, admission and refusals, the attributes and objects returned. The expected
values are hand-computed fixtures (the same cases as checks/native_tests/survival_check.mojo, which checks the
kernels exactly)."""
import math

import numpy as np
import pytest

import mojolearn

DUR = [1, 2, 2, 3, 5]
EV = [1, 1, 0, 1, 0]


def test_defaults():
    km = mojolearn.KaplanMeierFitter()
    assert km.alpha == 0.05 and km.label is None and km.ci_transform == "log-log" and km.device is None


def test_fit_attributes():
    km = mojolearn.KaplanMeierFitter().fit(DUR, EV)
    assert km.fit(DUR, EV) is km
    np.testing.assert_array_equal(np.asarray(km.timeline_), [0.0, 1.0, 2.0, 3.0, 5.0])
    np.testing.assert_allclose(np.asarray(km.survival_function_), [1.0, 0.8, 0.6, 0.3, 0.3], rtol=1e-13)
    np.testing.assert_allclose(np.asarray(km.cumulative_density_), [0.0, 0.2, 0.4, 0.7, 0.7], rtol=1e-13, atol=1e-15)
    np.testing.assert_allclose(np.asarray(km.variance_), [0.0, 0.05, 0.05 + 1 / 12, 19 / 30, 19 / 30], rtol=1e-13)
    ci = np.asarray(km.confidence_interval_)
    assert ci.shape == (5, 2) and ci.dtype == np.float64
    assert ci[0, 0] == 1.0 and ci[0, 1] == 1.0
    assert np.all(ci[1:, 0] < np.asarray(km.survival_function_)[1:])
    table = np.asarray(km.event_table_)
    assert table.shape == (5, 6)
    np.testing.assert_array_equal(table[:, 5], [5, 5, 4, 2, 1])  # at risk
    np.testing.assert_array_equal(table[:, 3], [0, 0, 1, 0, 1])  # censored
    assert km.median_survival_time_ == 3.0
    assert np.asarray(km.median_confidence_interval_).shape == (2,)
    assert km.alpha_ == 0.05 and km.label_ == "KM_estimate" and km.n_samples_ == 5


def test_reads():
    km = mojolearn.KaplanMeierFitter().fit(DUR, EV)
    assert km.survival_function_at_times(2.5) == pytest.approx(0.6, rel=1e-13)
    assert isinstance(km.predict(0.5), float)
    np.testing.assert_allclose(np.asarray(km.survival_function_at_times([0.5, 2.5, 10])), [1.0, 0.6, 0.3], rtol=1e-13)
    assert km.survival_function_at_times(1.5, interpolate=True) == pytest.approx(0.7, rel=1e-13)
    assert km.cumulative_density_at_times(2.5) == pytest.approx(0.4, rel=1e-13)
    assert km.percentile(0.7) == 2.0
    assert math.isinf(km.percentile(0.2))
    np.testing.assert_array_equal(np.asarray(km.at_risk_counts([2.0])), [[2.0, 1.0, 2.0]])


def test_timeline_entry_weights_alpha():
    km = mojolearn.KaplanMeierFitter().fit(DUR, EV, timeline=[4.0, 0.0, 2.5])
    np.testing.assert_array_equal(np.asarray(km.timeline_), [0.0, 2.5, 4.0])
    np.testing.assert_allclose(np.asarray(km.survival_function_), [1.0, 0.6, 0.3], rtol=1e-13)
    km = mojolearn.KaplanMeierFitter().fit([3, 4, 5], entry=[0, 2, 4])
    np.testing.assert_array_equal(np.asarray(km.event_table_)[:, 5], [1, 2, 2, 2, 1])
    w = mojolearn.KaplanMeierFitter().fit([1, 2, 3], [1, 1, 0], weights=[2.0, 1.0, 1.0])
    u = mojolearn.KaplanMeierFitter().fit([1, 1, 2, 3], [1, 1, 1, 0])
    np.testing.assert_allclose(np.asarray(w.survival_function_), np.asarray(u.survival_function_), rtol=1e-14)
    narrow = np.asarray(mojolearn.KaplanMeierFitter(alpha=0.5).fit(DUR, EV).confidence_interval_)
    wide = np.asarray(mojolearn.KaplanMeierFitter().fit(DUR, EV, alpha=0.05).confidence_interval_)
    assert np.all(narrow[1:, 0] >= wide[1:, 0])
    for transform in ("log", "plain"):
        ci = np.asarray(mojolearn.KaplanMeierFitter(ci_transform=transform).fit(DUR, EV).confidence_interval_)
        assert np.all((ci >= 0.0) & (ci <= 1.0))


@pytest.mark.parametrize("call, words", [
    (lambda: mojolearn.KaplanMeierFitter().fit([1.0, float("nan")]), "finite"),
    (lambda: mojolearn.KaplanMeierFitter().fit([1, 2], [1]), "event_observed"),
    (lambda: mojolearn.KaplanMeierFitter().fit([1, 2], weights=[1.0, -1.0]), "positive"),
    (lambda: mojolearn.KaplanMeierFitter().fit([1, 2], entry=[0, 3]), "entry"),
    (lambda: mojolearn.KaplanMeierFitter(ci_transform="logit").fit([1, 2]), "ci_transform"),
    (lambda: mojolearn.KaplanMeierFitter(alpha=1.5).fit([1, 2]), "alpha"),
    (lambda: mojolearn.KaplanMeierFitter().fit([[1, 2], [3, 4]]), "one-dimensional"),
    (lambda: mojolearn.KaplanMeierFitter().percentile(0.5), "not fitted"),
    (lambda: mojolearn.multivariate_logrank_test([1, 2], [0, 0]), "two different"),
    (lambda: mojolearn.logrank_test([1, 2], [3, 4], weightings="gehan"), "weightings"),
    (lambda: mojolearn.logrank_test([1, 2], [3, 4], weightings="fleming-harrington"), "p and q"),
    (lambda: mojolearn.logrank_test([1, 2], [3, 4], t_0=-2), "t_0"),
])
def test_refusals(call, words):
    with pytest.raises(ValueError, match=words):
        call()


@pytest.mark.skipif(mojolearn.vendor() != "cpu",
                    reason="KaplanMeierFitter and the log-rank tests run on the GPU of a GPU installation")
def test_gpu_refused_on_a_cpu_only_installation():
    with pytest.raises(ValueError):
        mojolearn.KaplanMeierFitter(device="gpu").fit(DUR, EV)
    with pytest.raises(ValueError):
        mojolearn.logrank_test([1, 3], [2, 4], device="gpu")


def test_logrank_results():
    r = mojolearn.logrank_test([1, 3], [2, 4])
    from mojolearn._survival import StatisticalResult
    assert type(r) is StatisticalResult
    assert r.test_statistic == pytest.approx(8 / 13, rel=1e-13)
    assert r.degrees_of_freedom == 1 and r.test_name == "logrank_test" and r.null_distribution == "chi squared"
    assert 0.0 < r.p_value < 1.0
    assert mojolearn.logrank_test([1, 3], [2, 4], weightings="wilcoxon").test_statistic == pytest.approx(4 / 7, rel=1e-13)
    assert mojolearn.logrank_test([1, 3], [2, 4], weightings="peto").test_statistic == pytest.approx(4 / 7, rel=1e-13)
    fh = mojolearn.logrank_test([1, 3], [2, 4], weightings="fleming-harrington", p=1, q=0)
    assert fh.test_statistic == pytest.approx(4 / 7, rel=1e-13)
    k = mojolearn.multivariate_logrank_test([1, 2, 3], ["a", "b", "c"])
    assert k.test_statistic == pytest.approx(2.6, rel=1e-13) and k.degrees_of_freedom == 2 and k.n_groups == 3
    assert k.p_value == pytest.approx(math.exp(-1.3), rel=1e-12)  # float64 tail since lane survival-2
    two = mojolearn.multivariate_logrank_test([1, 3, 2, 4], [0, 0, 1, 1])
    assert two.test_statistic == pytest.approx(8 / 13, rel=1e-13)
