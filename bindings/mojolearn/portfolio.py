# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# Maintainer notes (lane nf-portfolio-rsf, 2026-12-01): the Python door of the portfolio family. Each public function
# is ONE native call, `_DOOR(op, args, _CONTEXT)`: the compiled door `x_portfolio_call` (bindings/portfolio_door.mojo,
# in both portfolio bindings) admits the arguments, makes every refusal, selects the image that runs the call
# (`_mojolearn_x_portfolio`, or its CPU column `_mojolearn_x_portfolio_host` for device="cpu") and runs its table
# "mojolearn.portfolio.v1" (portfolio/words.mojo) with the GIL released. The three quadratic-program methods are
# solved by the optimize family's ADMM body (optimize/qp_body.mojo). Python here only forwards the arguments and
# holds the result class; the operation codes are the door's `PF_DOOR_*`.
"""Portfolio construction: minimum variance, mean-variance, maximum Sharpe ratio and risk parity portfolios, for one
portfolio or for a batch of portfolios at once.

The functions follow PyPortfolioOpt's ``EfficientFrontier`` (``min_volatility``, ``max_quadratic_utility``,
``efficient_return``, ``max_sharpe``) for the three quadratic programs, with its argument names
(``weight_bounds``, ``risk_aversion``, ``target_return``, ``risk_free_rate``), and the risk budgeting portfolio of
the riskParityPortfolio package for :func:`risk_parity`. The quadratic programs are solved by OSQP's ADMM (the
solver of :func:`mojolearn.optimize.solve_qp`); risk parity by cyclical coordinate descent on Spinu's convex
formulation.

Every array argument may carry a leading batch axis: many expected-return scenarios over one covariance, many
resampled covariances, or both, are solved together (on the GPU, one portfolio per thread), and an argument without
the axis is shared by every portfolio. The computation is float32 and the results are float32 ``mojolearn.Array``
values. In ``identical`` mode, Mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs.

Examples
--------
>>> import numpy as np, mojolearn
>>> cov = np.array([[0.04, 0.006], [0.006, 0.09]])
>>> mu = np.array([0.08, 0.12])
>>> res = mojolearn.portfolio.max_sharpe(mu, cov, risk_free_rate=0.02)
>>> res.status
'solved'
>>> rp = mojolearn.portfolio.risk_parity(cov)
>>> np.round(np.asarray(rp.risk_contributions), 3)
array([0.5, 0.5], dtype=float32)
"""
from . import _backend as _portfolio_backend
from . import _native_family_bridge as _portfolio_bridge

__all__ = ["min_variance", "mean_variance", "max_sharpe", "risk_parity", "PortfolioResult"]

# The portfolio bindings (the GPU image and its CPU identical image), connected once, at this module's import, never
# on a call.
_portfolio_bridge.connect_bindings("_mojolearn_x_portfolio")
_CONTEXT = _portfolio_bridge.shared_context()


def _connect():
    # glue: the door of the default tier's image, read once at import from the connection record
    record = _CONTEXT["family_binding_connections"]["_mojolearn_x_portfolio"][_portfolio_backend.default_mode()]
    if len(record) == 1:
        reason = record[0]

        def unavailable(*args):
            raise ImportError("mojolearn.portfolio needs the compiled _mojolearn_x_portfolio binding: " + reason)
        return unavailable
    return record[0].x_portfolio_call


_DOOR = _connect()


class PortfolioResult:
    """The result of a portfolio function.

    For a batch, every attribute has a leading batch axis (``status`` is then a list of strings).

    Attributes
    ----------
    weights : mojolearn.Array
        The portfolio weights, shape ``(n,)`` (``(B, n)`` for a batch); NaN when the portfolio was not solved.
    risk_contributions : mojolearn.Array
        Each asset's share of the portfolio variance, ``w_i (cov @ w)_i / (w @ cov @ w)``; the shares sum to 1.
    expected_return : float
        ``mu @ w`` (NaN when no ``mu`` was given).
    variance : float
        ``w @ cov @ w``.
    volatility : float
        The square root of the variance.
    sharpe_ratio : float
        ``(expected_return - risk_free_rate) / volatility`` (NaN when no ``mu`` was given).
    status : str
        ``'solved'``, ``'maximum iterations reached'``, ``'primal infeasible'``, ``'dual infeasible'``,
        ``'problem non convex'``, ``'no portfolio with a positive excess return'`` or ``'invalid input'``.
    status_val : int
        The status as a number: 1, -2, -3, -4, -7, -8 or -9 (OSQP's codes for the first five).
    iterations : int
        Solver iterations (ADMM iterations, or coordinate-descent sweeps for risk parity).
    """


def min_variance(cov, mu=None, *, weight_bounds=(0.0, 1.0), budget=1.0, risk_free_rate=0.0, eps_abs=1e-5,
                 eps_rel=1e-5, max_iter=10000, numeric_mode=None, device=None):
    """The minimum variance portfolio: ``minimize w @ cov @ w`` subject to ``sum(w) == budget`` and the weight bounds.

    This is PyPortfolioOpt's ``EfficientFrontier(mu, cov, weight_bounds).min_volatility()``.

    Parameters
    ----------
    cov : array_like of shape (n, n) or (B, n, n)
        The covariance of the asset returns, symmetric positive semidefinite. Only its upper triangle is read.
    mu : array_like of shape (n,) or (B, n), optional
        The expected returns, used only to report ``expected_return`` and ``sharpe_ratio``.
    weight_bounds : (lower, upper), default (0.0, 1.0)
        The bounds of every weight: each is a number, an array of shape (n,) or (B, n), or None for no bound.
        ``(0, 1)`` is long only; ``(-1, 1)`` allows short positions.
    budget : float, default 1.0
        The sum of the weights.
    risk_free_rate : float, default 0.0
        The risk-free rate of the reported Sharpe ratio.
    eps_abs, eps_rel : float, default 1e-5
        The absolute and relative tolerances of the solver's termination test.
    max_iter : int, default 10000
        The most solver iterations.
    numeric_mode : {'identical', 'fast'}, optional
        The numeric tier; None uses the package default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device.

    Returns
    -------
    PortfolioResult

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> res = mojolearn.portfolio.min_variance(np.diag([1.0, 4.0]))
    >>> np.round(np.asarray(res.weights), 3)
    array([0.8, 0.2], dtype=float32)
    """
    return _DOOR(1, (PortfolioResult(), cov, mu, weight_bounds, budget, risk_free_rate, eps_abs, eps_rel, max_iter,
                     numeric_mode, device), _CONTEXT)


def mean_variance(mu, cov, *, risk_aversion=1.0, target_return=None, weight_bounds=(0.0, 1.0), budget=1.0,
                  risk_free_rate=0.0, eps_abs=1e-5, eps_rel=1e-5, max_iter=10000, numeric_mode=None, device=None):
    """The mean-variance portfolio.

    Without ``target_return``: ``maximize mu @ w - risk_aversion / 2 * w @ cov @ w`` (PyPortfolioOpt's
    ``max_quadratic_utility``). With ``target_return``: the minimum variance portfolio whose expected return is at
    least the target (PyPortfolioOpt's ``efficient_return``). Both subject to ``sum(w) == budget`` and the weight
    bounds.

    Parameters
    ----------
    mu : array_like of shape (n,) or (B, n)
        The expected returns.
    cov : array_like of shape (n, n) or (B, n, n)
        The covariance of the asset returns. Only its upper triangle is read.
    risk_aversion : float, default 1.0
        The risk aversion (positive); not used with ``target_return``.
    target_return : float or array_like of shape (B,), optional
        The least expected return; one per portfolio of a batch, or one for all.
    weight_bounds : (lower, upper), default (0.0, 1.0)
        The bounds of every weight: each is a number, an array of shape (n,) or (B, n), or None for no bound.
    budget : float, default 1.0
        The sum of the weights.
    risk_free_rate : float, default 0.0
        The risk-free rate of the reported Sharpe ratio.
    eps_abs, eps_rel : float, default 1e-5
        The absolute and relative tolerances of the solver's termination test.
    max_iter : int, default 10000
        The most solver iterations.
    numeric_mode : {'identical', 'fast'}, optional
        The numeric tier; None uses the package default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Returns
    -------
    PortfolioResult

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> res = mojolearn.portfolio.mean_variance([0.3, 0.1], np.eye(2), weight_bounds=(None, None))
    >>> np.round(np.asarray(res.weights), 3)
    array([0.6, 0.4], dtype=float32)
    >>> # an efficient frontier: 50 target returns at once
    >>> frontier = mojolearn.portfolio.mean_variance([0.3, 0.1], np.eye(2), target_return=np.linspace(0.1, 0.3, 50))
    >>> frontier.weights.shape
    (50, 2)
    """
    return _DOOR(2, (PortfolioResult(), mu, cov, risk_aversion, target_return, weight_bounds, budget, risk_free_rate,
                     eps_abs, eps_rel, max_iter, numeric_mode, device), _CONTEXT)


def max_sharpe(mu, cov, *, risk_free_rate=0.0, weight_bounds=(0.0, 1.0), budget=1.0, eps_abs=1e-5, eps_rel=1e-5,
               max_iter=10000, numeric_mode=None, device=None):
    """The maximum Sharpe ratio (tangency) portfolio.

    ``maximize (mu @ w - risk_free_rate) / sqrt(w @ cov @ w)`` subject to ``sum(w) == budget`` and the weight bounds,
    solved as a quadratic program in homogenized variables, as PyPortfolioOpt's ``max_sharpe`` does. When no
    portfolio within the bounds has an expected return above the risk-free rate, the status is
    ``'no portfolio with a positive excess return'`` (or ``'primal infeasible'``) and the weights are NaN.

    Parameters
    ----------
    mu : array_like of shape (n,) or (B, n)
        The expected returns.
    cov : array_like of shape (n, n) or (B, n, n)
        The covariance of the asset returns. Only its upper triangle is read.
    risk_free_rate : float, default 0.0
        The risk-free rate.
    weight_bounds : (lower, upper), default (0.0, 1.0)
        The bounds of every weight: each is a number, an array of shape (n,) or (B, n), or None for no bound.
    budget : float, default 1.0
        The sum of the weights (positive).
    eps_abs, eps_rel : float, default 1e-5
        The absolute and relative tolerances of the solver's termination test.
    max_iter : int, default 10000
        The most solver iterations.
    numeric_mode : {'identical', 'fast'}, optional
        The numeric tier; None uses the package default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Returns
    -------
    PortfolioResult

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> res = mojolearn.portfolio.max_sharpe([0.2, 0.1], np.eye(2))
    >>> np.round(np.asarray(res.weights), 3)
    array([0.667, 0.333], dtype=float32)
    """
    return _DOOR(3, (PortfolioResult(), mu, cov, risk_free_rate, weight_bounds, budget, eps_abs, eps_rel, max_iter,
                     numeric_mode, device), _CONTEXT)


def risk_parity(cov, risk_budget=None, mu=None, *, risk_free_rate=0.0, tol=1e-6, max_iter=1000, numeric_mode=None,
                device=None):
    """The risk parity (risk budgeting) portfolio: long-only weights summing to 1 whose shares of the portfolio
    variance are the risk budgets.

    Solved by cyclical coordinate descent on Spinu's convex formulation (the ``cyclical-spinu`` method of the
    riskParityPortfolio package).

    Parameters
    ----------
    cov : array_like of shape (n, n) or (B, n, n)
        The covariance of the asset returns, with a positive diagonal. Only its upper triangle is read.
    risk_budget : array_like of shape (n,) or (B, n), optional
        The target risk shares, positive (they are normalized to sum 1). None: equal shares.
    mu : array_like of shape (n,) or (B, n), optional
        The expected returns, used only to report ``expected_return`` and ``sharpe_ratio``.
    risk_free_rate : float, default 0.0
        The risk-free rate of the reported Sharpe ratio.
    tol : float, default 1e-6
        Stop when every ``|w_i (cov @ w)_i - b_i|``, on the unnormalized weights, is at most ``tol``.
    max_iter : int, default 1000
        The most coordinate-descent sweeps.
    numeric_mode : {'identical', 'fast'}, optional
        The numeric tier; None uses the package default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Returns
    -------
    PortfolioResult

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> res = mojolearn.portfolio.risk_parity(np.diag([1.0, 4.0]))
    >>> np.round(np.asarray(res.weights), 3)
    array([0.667, 0.333], dtype=float32)
    """
    return _DOOR(4, (PortfolioResult(), cov, risk_budget, mu, risk_free_rate, tol, max_iter, numeric_mode, device),
                 _CONTEXT)
