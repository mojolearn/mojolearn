# SPDX-License-Identifier: Apache-2.0
"""mojolearn.portfolio at the Python boundary, through the shipped adapter over the C library (audit parity-tests E,
chunk 6, 2026-12-09).

Moved from the old package's bindings/mojolearn/tests/test_portfolio_boundary.py (last held at e8b04101e1^). The closed
forms (minimum variance, the binding bound, mean-variance, the target, maximum Sharpe and its unsolved case, the
invalid bound pair, risk parity and its budgets, the batch invariant, device words against the host's) are native in
portfolio/checks/portfolio_suite.mojo; these keep the public result object (class, array and scalar types, dtypes,
status words and codes), the bound and batch forms the boundary admits, and the refusals the old test listed with their
exception classes, including a callable that must never be called. Expected values are the closed forms the old test
wrote out. Outputs are NumPy arrays when NumPy is installed (the adapter's form; the old package returned
mojolearn.Array). Independent tests (pytest -n <cores>).
"""
import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402

portfolio = ml.portfolio
DIAG = np.diag([1.0, 4.0])
EYE = np.eye(2)


def _a(x):
    return np.asarray(x)


def test_min_variance_result_object():
    res = portfolio.min_variance(DIAG)
    assert isinstance(res, portfolio.PortfolioResult)
    assert isinstance(res.weights, (np.ndarray, ml.Array)) and _a(res.weights).shape == (2,)
    assert _a(res.weights).dtype == np.float32
    assert _a(res.risk_contributions).shape == (2,)
    assert res.status == "solved" and res.status_val == 1
    assert isinstance(res.iterations, int) and res.iterations > 0
    assert np.allclose(_a(res.weights), [0.8, 0.2], atol=2e-3, rtol=0)
    assert abs(res.variance - 0.8) < 2e-3
    assert np.isnan(res.expected_return) and np.isnan(res.sharpe_ratio)
    for name in ("variance", "volatility", "expected_return", "sharpe_ratio"):
        assert isinstance(getattr(res, name), float), name


def test_bounds_forms():
    res = portfolio.min_variance(DIAG, weight_bounds=(0.0, 0.7))
    assert np.allclose(_a(res.weights), [0.7, 0.3], atol=2e-3, rtol=0)
    res = portfolio.min_variance(DIAG, weight_bounds=(None, [0.7, 1.0]))
    assert np.allclose(_a(res.weights), [0.7, 0.3], atol=2e-3, rtol=0)
    res = portfolio.mean_variance([0.3, 0.1], EYE, weight_bounds=(None, None))
    assert np.allclose(_a(res.weights), [0.6, 0.4], atol=2e-3, rtol=0)


def test_batch_shapes_and_sharing():
    mus = np.array([[0.2, 0.1], [0.1, 0.2], [0.15, 0.15]])
    res = portfolio.max_sharpe(mus, EYE)
    assert _a(res.weights).shape == (3, 2) and _a(res.risk_contributions).shape == (3, 2)
    assert list(res.status) == ["solved"] * 3
    assert _a(res.status_val).shape == (3,) and _a(res.status_val).dtype == np.int32
    assert _a(res.sharpe_ratio).shape == (3,)
    one = portfolio.max_sharpe(mus[1], EYE)
    assert _a(res.weights)[1].tobytes() == _a(one.weights).tobytes()


def test_invalid_bounds_status_word():
    res = portfolio.min_variance(DIAG, weight_bounds=([0.0, 0.5], [1.0, 0.2]))
    assert res.status == "invalid input" and res.status_val == -9
    assert np.isnan(_a(res.weights)).all()


_REFUSALS = [
    ("cov (2, 3)", lambda: portfolio.min_variance(np.ones((2, 3))), ValueError),
    ("mu None", lambda: portfolio.mean_variance(None, EYE), TypeError),
    ("mu length 3", lambda: portfolio.mean_variance([0.1, 0.2, 0.3], EYE), ValueError),
    ("risk_aversion 0", lambda: portfolio.mean_variance([0.1, 0.2], EYE, risk_aversion=0.0), ValueError),
    ("budget -1", lambda: portfolio.max_sharpe([0.1, 0.2], EYE, budget=-1.0), ValueError),
    ("weight_bounds scalar", lambda: portfolio.min_variance(DIAG, weight_bounds=0.5), TypeError),
    ("max_iter 0", lambda: portfolio.min_variance(DIAG, max_iter=0), ValueError),
    ("eps both 0", lambda: portfolio.min_variance(DIAG, eps_abs=0.0, eps_rel=0.0), ValueError),
    ("tol -1", lambda: portfolio.risk_parity(DIAG, tol=-1.0), ValueError),
    ("batch cov mismatch", lambda: portfolio.max_sharpe(np.ones((3, 2)), np.ones((2, 2, 2))), ValueError),
]


@pytest.mark.parametrize("name,call,err", _REFUSALS, ids=[r[0] for r in _REFUSALS])
def test_refusals(name, call, err):
    with pytest.raises(err):
        call()


def test_callable_never_called():
    calls = []

    def budget():
        calls.append(True)
        return 1.0

    with pytest.raises((TypeError, ValueError)):
        portfolio.min_variance(DIAG, budget=budget)
    assert calls == []
