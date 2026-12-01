# SPDX-License-Identifier: Apache-2.0
"""mojolearn.portfolio at the Python API boundary (lane nf-portfolio-rsf, 2026-12-01): what the four functions admit,
refuse and return. The expected values are closed forms worked in portfolio/checks/portfolio_suite.mojo (stored here
as literals); the numerical checks are native. The comparison with PyPortfolioOpt and riskParityPortfolio is run
outside the package (no such dependency here)."""
import numpy as np
import pytest

import mojolearn
from mojolearn import portfolio

DIAG = np.diag([1.0, 4.0])
EYE = np.eye(2)


def _a(x):
    return np.asarray(x)


def test_min_variance_result_object():
    res = portfolio.min_variance(DIAG)
    assert isinstance(res, portfolio.PortfolioResult)
    assert isinstance(res.weights, mojolearn.Array) and res.weights.shape == (2,)
    assert _a(res.weights).dtype == np.float32
    assert res.risk_contributions.shape == (2,)
    assert res.status == "solved" and res.status_val == 1
    assert isinstance(res.iterations, int) and res.iterations > 0
    np.testing.assert_allclose(_a(res.weights), [0.8, 0.2], atol=2e-3)
    assert abs(res.variance - 0.8) < 2e-3
    assert np.isnan(res.expected_return) and np.isnan(res.sharpe_ratio)
    for name in ("variance", "volatility", "expected_return", "sharpe_ratio"):
        assert isinstance(getattr(res, name), float)


def test_bounds_forms():
    # a scalar bound, an array bound, None
    res = portfolio.min_variance(DIAG, weight_bounds=(0.0, 0.7))
    np.testing.assert_allclose(_a(res.weights), [0.7, 0.3], atol=2e-3)
    res = portfolio.min_variance(DIAG, weight_bounds=(None, [0.7, 1.0]))
    np.testing.assert_allclose(_a(res.weights), [0.7, 0.3], atol=2e-3)
    res = portfolio.mean_variance([0.3, 0.1], EYE, weight_bounds=(None, None))
    np.testing.assert_allclose(_a(res.weights), [0.6, 0.4], atol=2e-3)


def test_batch_shapes_and_sharing():
    mus = np.array([[0.2, 0.1], [0.1, 0.2], [0.15, 0.15]])
    res = portfolio.max_sharpe(mus, EYE)
    assert res.weights.shape == (3, 2) and res.risk_contributions.shape == (3, 2)
    assert list(res.status) == ["solved"] * 3
    assert res.status_val.shape == (3,) and _a(res.status_val).dtype == np.int32
    assert res.sharpe_ratio.shape == (3,)
    one = portfolio.max_sharpe(mus[1], EYE)
    assert _a(res.weights)[1].tobytes() == _a(one.weights).tobytes()


def test_frontier_targets_name_the_batch():
    res = portfolio.mean_variance([0.1, 0.3], DIAG, target_return=[0.15, 0.2, 0.25])
    assert res.weights.shape == (3, 2)
    np.testing.assert_allclose(_a(res.weights)[1], [0.5, 0.5], atol=2e-3)


def test_max_sharpe_closed_form_and_not_solved():
    res = portfolio.max_sharpe([0.2, 0.1], EYE)
    np.testing.assert_allclose(_a(res.weights), [2 / 3, 1 / 3], atol=3e-3)
    bad = portfolio.max_sharpe([-0.1, -0.2], EYE)
    assert bad.status != "solved" and np.isnan(_a(bad.weights)).all()


def test_invalid_bounds_status():
    res = portfolio.min_variance(DIAG, weight_bounds=([0.0, 0.5], [1.0, 0.2]))
    assert res.status == "invalid input" and res.status_val == -9
    assert np.isnan(_a(res.weights)).all()


def test_risk_parity():
    res = portfolio.risk_parity(DIAG)
    np.testing.assert_allclose(_a(res.weights), [2 / 3, 1 / 3], atol=1e-4)
    np.testing.assert_allclose(_a(res.risk_contributions), [0.5, 0.5], atol=1e-4)
    res = portfolio.risk_parity(EYE, [1.0, 3.0])
    np.testing.assert_allclose(_a(res.risk_contributions), [0.25, 0.75], atol=1e-4)
    assert portfolio.risk_parity(np.diag([1.0, 0.0])).status_val == -9


def test_device_cpu_matches_default():
    a = portfolio.risk_parity(DIAG)
    b = portfolio.risk_parity(DIAG, device="cpu")
    assert _a(a.weights).tobytes() == _a(b.weights).tobytes()


@pytest.mark.parametrize("call, err", [
    (lambda: portfolio.min_variance(np.ones((2, 3))), ValueError),
    (lambda: portfolio.mean_variance(None, EYE), TypeError),
    (lambda: portfolio.mean_variance([0.1, 0.2, 0.3], EYE), ValueError),
    (lambda: portfolio.mean_variance([0.1, 0.2], EYE, risk_aversion=0.0), ValueError),
    (lambda: portfolio.max_sharpe([0.1, 0.2], EYE, budget=-1.0), ValueError),
    (lambda: portfolio.min_variance(DIAG, weight_bounds=0.5), TypeError),
    (lambda: portfolio.min_variance(DIAG, max_iter=0), ValueError),
    (lambda: portfolio.min_variance(DIAG, eps_abs=0.0, eps_rel=0.0), ValueError),
    (lambda: portfolio.risk_parity(DIAG, tol=-1.0), ValueError),
    (lambda: portfolio.max_sharpe(np.ones((3, 2)), np.ones((2, 2, 2))), ValueError),
])
def test_refusals(call, err):
    with pytest.raises(err):
        call()


def test_callable_never_called():
    with pytest.raises((TypeError, ValueError)):
        portfolio.min_variance(DIAG, budget=lambda: 1.0)
