# SPDX-License-Identifier: Apache-2.0
"""mojolearn.mcrisk value at risk, expected shortfall, Monte Carlo VaR and stress scenarios (lane nf-montecarlo,
2026-12-01) at the Python API boundary: var_es / value_at_risk / expected_shortfall, monte_carlo_var and stress_test;
their admission (shapes, confidence, distribution), refusals by name and the returned objects, against values worked
out here with NumPy's sort. The bodies' exact checks are native (mcrisk/checks/risk_check.mojo)."""
import math

import numpy as np
import pytest

from mojolearn import mcrisk


def test_hand_values_and_ties():
    pnl = [-3.0, 1.0, -1.0, 2.0, 0.5]
    assert mcrisk.value_at_risk(pnl, 0.8) == 3.0
    assert mcrisk.expected_shortfall(pnl, 0.6) == 2.0
    r = mcrisk.var_es([-1.0, -1.0, -1.0, 0.0, 5.0], 0.6)
    assert (r.value_at_risk, r.expected_shortfall, r.k) == (1.0, 1.0, 2)


def test_columns_against_a_sort():
    pnl = np.random.default_rng(5).normal(0.0, 10.0, (9000, 3)).astype(np.float32)
    r = mcrisk.var_es(pnl, 0.99)
    k = int(9000 * 0.01 + 1e-9)
    assert r.k == k
    srt = np.sort(pnl, axis=0)
    np.testing.assert_array_equal(np.asarray(r.value_at_risk), -srt[k - 1])
    np.testing.assert_allclose(np.asarray(r.expected_shortfall), -srt[:k].astype(np.float64).mean(axis=0), rtol=1e-5)


def test_refusals():
    with pytest.raises(ValueError, match="confidence"):
        mcrisk.value_at_risk([1.0, 2.0], 1.0)
    with pytest.raises(ValueError, match="finite"):
        mcrisk.value_at_risk([1.0, float("nan")], 0.5)
    with pytest.raises(ValueError, match="pnl"):
        mcrisk.value_at_risk(np.zeros((2, 2, 2), np.float32), 0.5)
    cov = np.array([[1.0, 2.0], [2.0, 1.0]], dtype=np.float32)
    with pytest.raises(ValueError, match="positive definite"):
        mcrisk.monte_carlo_var([1.0, 1.0], [0.0, 0.0], cov, n_scenarios=100)
    with pytest.raises(ValueError, match="df"):
        mcrisk.monte_carlo_var([1.0], [0.0], [[1.0]], distribution="t")
    with pytest.raises(ValueError, match="scenarios"):
        mcrisk.stress_test([1.0, 2.0], [[1.0, 2.0, 3.0]])


def test_monte_carlo_var_normal_closed_form():
    cov = np.array([[0.04, 0.01], [0.01, 0.09]], dtype=np.float32)
    r = mcrisk.monte_carlo_var([1.0, 0.5], [0.0, 0.0], cov, 0.975, n_scenarios=200000, random_state=8,
                               return_pnl=True)
    s = math.sqrt(0.04 + 0.01 + 0.25 * 0.09)
    assert abs(r.value_at_risk - 1.959963984540054 * s) < 0.02 * 1.96 * s
    assert np.asarray(r.pnl).shape == (200000,)
    again = mcrisk.monte_carlo_var([1.0, 0.5], [0.0, 0.0], cov, 0.975, n_scenarios=200000, random_state=8)
    assert again.value_at_risk == r.value_at_risk and not hasattr(again, "pnl")


def test_stress():
    out = np.asarray(mcrisk.stress_test([1.0, -2.0], [[-0.1, 0.05], [0.2, 0.0]]))
    np.testing.assert_allclose(out, [-0.2, 0.2], atol=1e-7)
