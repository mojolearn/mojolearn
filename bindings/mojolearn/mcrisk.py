# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# Maintainer notes (lane nf-montecarlo, 2026-12-01): every public function below is ONE native call,
# `_NATIVE(None, op, args, _NATIVE_CONTEXT)`: the compiled entry `x_mcrisk_call` of the family's host binding
# (bindings/mcrisk_family_door.mojo; the door bindings/mcrisk_native_door.mojo) admits the arguments, makes every
# refusal, selects the binding that runs the call (`_mojolearn_mcrisk`, or its CPU column `_mojolearn_mcrisk_host` for
# device="cpu") and runs its table with the GIL released. Python here only forwards the arguments; the operation
# words are the door's MCRISK_OPN_* (bindings/mcrisk_opnames.mojo), the output codes mcrisk/bs.mojo BS_*.
"""Option pricing and risk: closed-form Black-Scholes, SDE paths and Monte Carlo pricing.

The closed-form functions follow ``py_vollib``: :func:`black_scholes` and
:func:`black_scholes_merton` give the price of a European call (``flag='c'``) or put
(``flag='p'``), and :func:`delta`, :func:`gamma`, :func:`vega`, :func:`theta` and
:func:`rho` its analytical Greeks with py_vollib's units (vega and rho per one
percentage point, theta per calendar day). :func:`implied_volatility` inverts the price
for the volatility. These take scalars or arrays; inputs of one element are broadcast
against the others, and every array input must have the same shape.

:func:`simulate_gbm`, :func:`simulate_ou` and :func:`simulate_heston` simulate paths of
geometric Brownian motion, the Ornstein-Uhlenbeck process and the Heston model by
Euler-Maruyama, Milstein or the exact scheme. :func:`mc_european`, :func:`mc_asian`,
:func:`mc_barrier` and :func:`mc_american` price options by Monte Carlo under geometric
Brownian motion (the American option by least-squares Monte Carlo).

:func:`value_at_risk`, :func:`expected_shortfall` and :func:`var_es` measure the tail of
a P&L sample (historical simulation), :func:`monte_carlo_var` simulates the P&L of a
linear portfolio first, and :func:`stress_test` applies stress scenarios to positions.

:class:`GaussianCopula`, :class:`StudentTCopula`, :class:`ClaytonCopula`,
:class:`GumbelCopula` and :class:`FrankCopula` follow
``statsmodels.distributions.copula``: ``rvs``, ``pdf``, ``logpdf``, ``cdf`` (Archimedean)
and ``fit_corr_param`` (the parameter from Kendall's tau).

Random numbers come from counter-based streams: a draw is a function of
``random_state``, the path and the step only, so the same ``random_state`` gives the
same paths and prices on every run and every device. Computation is float32. In
``identical`` mode the results are the same bits on every supported device.

Examples
--------
>>> from mojolearn import mcrisk
>>> mcrisk.black_scholes("c", 100.0, 100.0, 1.0, 0.05, 0.2)
>>> mcrisk.implied_volatility(10.45, 100.0, 100.0, 1.0, 0.05, "c")
"""

from types import SimpleNamespace as _SimpleNamespace
from ._mode import CheckMixin as _CheckMixin
from . import _digest_rows_mcrisk  # noqa: F401 - the copulas' digest rows, at this module's import (lane cov-nf-b)

# The operation words of `x_mcrisk_call` (bindings/mcrisk_opnames.mojo MCRISK_OPN_*): one literal table.
_OP_BS = 0
_OP_IV = 1
_OP_SDE = 2
_OP_PRICE = 3
_OP_AMERICAN = 4
_OP_VAR = 5
_OP_MCVAR = 6
_OP_STRESS = 7
_OP_COPULA = 8
# The copula families and tasks (mcrisk/copula.mojo COP_*).
_COP_RVS = 0
_COP_LOGPDF = 1
_COP_PDF = 2
_COP_CDF = 3
_COP_FIT = 4
# The SDE models (mcrisk/paths.mojo SDE_*) and the Monte Carlo price kinds (mcrisk/pricing.mojo PR_*).
_GBM = 0
_OU = 1
_HESTON = 2
_EUROPEAN = 0
_ASIAN = 1  # the door reads `average` and makes it PR_ASIAN_ARITH (1) or PR_ASIAN_GEO (2)
_BARRIER = 3
# The outputs of the closed form (mcrisk/bs.mojo BS_*).
_PRICE = 0
_DELTA = 1
_GAMMA = 2
_VEGA = 3
_THETA = 4
_RHO = 5


def black_scholes(flag, S, K, t, r, sigma, *, numeric_mode=None, device=None):
    """Black-Scholes price of a European option on a non-dividend-paying underlying.

    Follows ``py_vollib.black_scholes.black_scholes``.

    Parameters
    ----------
    flag : {'c', 'p'} or sequence of them
        Call (``'c'``) or put (``'p'``); a sequence gives one flag per option.
    S : float or array-like
        Spot price of the underlying.
    K : float or array-like
        Strike.
    t : float or array-like
        Time to expiry in years.
    r : float or array-like
        Continuously compounded risk-free rate.
    sigma : float or array-like
        Annualised volatility.
    numeric_mode : {'identical', 'fast'} or None, default None
        Numeric mode; None uses the process default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device.

    Returns
    -------
    float or Array of float32
        The price: a float when every input is a scalar, else an array of the common shape.

    Examples
    --------
    >>> from mojolearn import mcrisk
    >>> mcrisk.black_scholes("p", 100.0, 110.0, 0.5, 0.03, 0.25)
    """
    return _NATIVE(None, _OP_BS, (flag, S, K, t, r, sigma, 0.0, _PRICE, numeric_mode, device), _NATIVE_CONTEXT)


def black_scholes_merton(flag, S, K, t, r, sigma, q, *, numeric_mode=None, device=None):
    """Black-Scholes-Merton price of a European option with a continuous dividend yield.

    Follows ``py_vollib.black_scholes_merton.black_scholes_merton``.

    Parameters
    ----------
    flag : {'c', 'p'} or sequence of them
        Call or put.
    S, K, t, r, sigma : float or array-like
        Spot, strike, time to expiry in years, risk-free rate and volatility.
    q : float or array-like
        Continuous dividend yield.
    numeric_mode : {'identical', 'fast'} or None, default None
        Numeric mode; None uses the process default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Returns
    -------
    float or Array of float32
        The price.

    Examples
    --------
    >>> from mojolearn import mcrisk
    >>> mcrisk.black_scholes_merton("c", 100.0, 95.0, 0.75, 0.04, 0.3, 0.02)
    """
    return _NATIVE(None, _OP_BS, (flag, S, K, t, r, sigma, q, _PRICE, numeric_mode, device), _NATIVE_CONTEXT)


def delta(flag, S, K, t, r, sigma, q=0.0, *, numeric_mode=None, device=None):
    """Delta: the derivative of the price with respect to the spot.

    Follows ``py_vollib.black_scholes_merton.greeks.analytical.delta`` (with ``q=0`` the
    Black-Scholes delta).

    Parameters
    ----------
    flag : {'c', 'p'} or sequence of them
        Call or put.
    S, K, t, r, sigma : float or array-like
        Spot, strike, time to expiry in years, risk-free rate and volatility.
    q : float or array-like, default 0.0
        Continuous dividend yield.
    numeric_mode : {'identical', 'fast'} or None, default None
        Numeric mode.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Returns
    -------
    float or Array of float32
        ``e^{-qt} N(d1)`` for a call, ``-e^{-qt} N(-d1)`` for a put.

    Examples
    --------
    >>> from mojolearn import mcrisk
    >>> mcrisk.delta("c", 100.0, 100.0, 1.0, 0.05, 0.2)
    """
    return _NATIVE(None, _OP_BS, (flag, S, K, t, r, sigma, q, _DELTA, numeric_mode, device), _NATIVE_CONTEXT)


def gamma(flag, S, K, t, r, sigma, q=0.0, *, numeric_mode=None, device=None):
    """Gamma: the second derivative of the price with respect to the spot.

    Follows ``py_vollib.black_scholes_merton.greeks.analytical.gamma``.

    Parameters
    ----------
    flag : {'c', 'p'} or sequence of them
        Call or put (gamma is the same for both).
    S, K, t, r, sigma : float or array-like
        Spot, strike, time to expiry in years, risk-free rate and volatility.
    q : float or array-like, default 0.0
        Continuous dividend yield.
    numeric_mode : {'identical', 'fast'} or None, default None
        Numeric mode.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Returns
    -------
    float or Array of float32
        ``e^{-qt} n(d1) / (S sigma sqrt(t))``.

    Examples
    --------
    >>> from mojolearn import mcrisk
    >>> mcrisk.gamma("c", 100.0, 100.0, 1.0, 0.05, 0.2)
    """
    return _NATIVE(None, _OP_BS, (flag, S, K, t, r, sigma, q, _GAMMA, numeric_mode, device), _NATIVE_CONTEXT)


def vega(flag, S, K, t, r, sigma, q=0.0, *, numeric_mode=None, device=None):
    """Vega per one percentage point of volatility.

    Follows ``py_vollib.black_scholes_merton.greeks.analytical.vega``: the derivative of
    the price with respect to the volatility, times 0.01.

    Parameters
    ----------
    flag : {'c', 'p'} or sequence of them
        Call or put (vega is the same for both).
    S, K, t, r, sigma : float or array-like
        Spot, strike, time to expiry in years, risk-free rate and volatility.
    q : float or array-like, default 0.0
        Continuous dividend yield.
    numeric_mode : {'identical', 'fast'} or None, default None
        Numeric mode.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Returns
    -------
    float or Array of float32
        ``0.01 S e^{-qt} n(d1) sqrt(t)``.

    Examples
    --------
    >>> from mojolearn import mcrisk
    >>> mcrisk.vega("c", 100.0, 100.0, 1.0, 0.05, 0.2)
    """
    return _NATIVE(None, _OP_BS, (flag, S, K, t, r, sigma, q, _VEGA, numeric_mode, device), _NATIVE_CONTEXT)


def theta(flag, S, K, t, r, sigma, q=0.0, *, numeric_mode=None, device=None):
    """Theta per calendar day.

    Follows ``py_vollib.black_scholes_merton.greeks.analytical.theta``: the derivative of
    the price with respect to calendar time, divided by 365.

    Parameters
    ----------
    flag : {'c', 'p'} or sequence of them
        Call or put.
    S, K, t, r, sigma : float or array-like
        Spot, strike, time to expiry in years, risk-free rate and volatility.
    q : float or array-like, default 0.0
        Continuous dividend yield.
    numeric_mode : {'identical', 'fast'} or None, default None
        Numeric mode.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Returns
    -------
    float or Array of float32
        The daily theta (negative for a long option in the usual case).

    Examples
    --------
    >>> from mojolearn import mcrisk
    >>> mcrisk.theta("p", 100.0, 100.0, 1.0, 0.05, 0.2)
    """
    return _NATIVE(None, _OP_BS, (flag, S, K, t, r, sigma, q, _THETA, numeric_mode, device), _NATIVE_CONTEXT)


def rho(flag, S, K, t, r, sigma, q=0.0, *, numeric_mode=None, device=None):
    """Rho per one percentage point of the risk-free rate.

    Follows ``py_vollib.black_scholes_merton.greeks.analytical.rho``: the derivative of
    the price with respect to ``r``, times 0.01.

    Parameters
    ----------
    flag : {'c', 'p'} or sequence of them
        Call or put.
    S, K, t, r, sigma : float or array-like
        Spot, strike, time to expiry in years, risk-free rate and volatility.
    q : float or array-like, default 0.0
        Continuous dividend yield.
    numeric_mode : {'identical', 'fast'} or None, default None
        Numeric mode.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Returns
    -------
    float or Array of float32
        ``0.01 K t e^{-rt} N(d2)`` for a call, ``-0.01 K t e^{-rt} N(-d2)`` for a put.

    Examples
    --------
    >>> from mojolearn import mcrisk
    >>> mcrisk.rho("c", 100.0, 100.0, 1.0, 0.05, 0.2)
    """
    return _NATIVE(None, _OP_BS, (flag, S, K, t, r, sigma, q, _RHO, numeric_mode, device), _NATIVE_CONTEXT)


def implied_volatility(price, S, K, t, r, flag, q=0.0, *, tol=1e-6, maxiter=100, numeric_mode=None, device=None):
    """The volatility at which the Black-Scholes(-Merton) price equals `price`.

    Follows ``py_vollib.black_scholes.implied_volatility.implied_volatility`` (argument
    order ``price, S, K, t, r, flag``; the dividend yield `q` is a keyword). The root is
    found by a safeguarded Newton iteration on the volatility inside ``[1e-6, 10]``: a
    Newton step when it stays inside the bracket the iteration has narrowed, otherwise
    the bracket's midpoint, stopping when one step moves the volatility by at most `tol`.
    The iteration count and the answer are the same on every device.

    Parameters
    ----------
    price : float or array-like
        The option price.
    S, K, t, r : float or array-like
        Spot, strike, time to expiry in years and risk-free rate.
    flag : {'c', 'p'} or sequence of them
        Call or put.
    q : float or array-like, default 0.0
        Continuous dividend yield.
    tol : float, default 1e-6
        Stop when one step changes the volatility by at most this much.
    maxiter : int, default 100
        The largest number of iterations.
    numeric_mode : {'identical', 'fast'} or None, default None
        Numeric mode.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Returns
    -------
    float or Array of float32
        The implied volatility. NaN where the price is below the option's intrinsic
        value, at or above its upper bound (the discounted spot for a call, the
        discounted strike for a put), or where `maxiter` iterations do not meet `tol`.

    Examples
    --------
    >>> from mojolearn import mcrisk
    >>> mcrisk.implied_volatility([10.45, 5.57], 100.0, 100.0, 1.0, 0.05, ["c", "p"])
    """
    return _NATIVE(None, _OP_IV, (price, S, K, t, r, flag, q, tol, maxiter, numeric_mode, device), _NATIVE_CONTEXT)



def simulate_gbm(S0, mu, sigma, T, n_steps, n_paths, *, method="euler", random_state=None, numeric_mode=None,
                 device=None):
    """Simulate paths of geometric Brownian motion ``dS = mu S dt + sigma S dW``.

    Parameters
    ----------
    S0 : float
        The initial value.
    mu : float
        The drift.
    sigma : float
        The volatility (non-negative).
    T : float
        The horizon (positive); the step is ``T / n_steps``.
    n_steps : int
        The number of steps.
    n_paths : int
        The number of paths.
    method : {'euler', 'milstein', 'exact'}, default 'euler'
        Euler-Maruyama, Milstein, or the exact log-normal step
        ``S exp((mu - sigma^2 / 2) dt + sigma sqrt(dt) z)``.
    random_state : int or None, default None
        The seed of the counter-based streams, an int in ``[0, 2**64)``. None uses 0, so
        a call without a seed is still reproducible.
    numeric_mode : {'identical', 'fast'} or None, default None
        Numeric mode; None uses the process default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device.

    Returns
    -------
    Array of shape (n_paths, n_steps + 1), float32
        Each path's values at ``0, dt, ..., T``.

    Examples
    --------
    >>> from mojolearn import mcrisk
    >>> paths = mcrisk.simulate_gbm(100.0, 0.05, 0.2, 1.0, 252, 1000, random_state=7)
    """
    return _NATIVE(None, _OP_SDE, (_GBM, method, S0, 0.0, mu, sigma, 0.0, 0.0, 0.0, 0.0, T, n_steps, n_paths,
                                   random_state, numeric_mode, device), _NATIVE_CONTEXT)


def simulate_ou(x0, kappa, theta, sigma, T, n_steps, n_paths, *, method="euler", random_state=None,
                numeric_mode=None, device=None):
    """Simulate paths of the Ornstein-Uhlenbeck process ``dX = kappa (theta - X) dt + sigma dW``.

    Parameters
    ----------
    x0 : float
        The initial value.
    kappa : float
        The rate of mean reversion (non-negative; positive for ``method='exact'``).
    theta : float
        The long-run mean.
    sigma : float
        The volatility (non-negative).
    T : float
        The horizon (positive).
    n_steps : int
        The number of steps.
    n_paths : int
        The number of paths.
    method : {'euler', 'milstein', 'exact'}, default 'euler'
        Euler-Maruyama (Milstein is the same scheme here, the noise being additive), or
        the exact Gaussian transition.
    random_state : int or None, default None
        The seed of the counter-based streams; None uses 0.
    numeric_mode : {'identical', 'fast'} or None, default None
        Numeric mode.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Returns
    -------
    Array of shape (n_paths, n_steps + 1), float32
        Each path's values at ``0, dt, ..., T``.

    Examples
    --------
    >>> from mojolearn import mcrisk
    >>> rates = mcrisk.simulate_ou(0.03, 0.5, 0.04, 0.01, 5.0, 60, 500, method="exact", random_state=1)
    """
    return _NATIVE(None, _OP_SDE, (_OU, method, x0, 0.0, 0.0, sigma, kappa, theta, 0.0, 0.0, T, n_steps, n_paths,
                                   random_state, numeric_mode, device), _NATIVE_CONTEXT)


def simulate_heston(S0, v0, mu, kappa, theta, xi, rho, T, n_steps, n_paths, *, method="euler", random_state=None,
                    numeric_mode=None, device=None):
    """Simulate paths of the Heston stochastic-volatility model.

    ``dS = mu S dt + sqrt(v) S dW1`` and ``dv = kappa (theta - v) dt + xi sqrt(v) dW2`` with
    ``corr(dW1, dW2) = rho``, by the full-truncation scheme: the variance enters the
    coefficients as ``max(v, 0)``.

    Parameters
    ----------
    S0 : float
        The initial price.
    v0 : float
        The initial variance (non-negative).
    mu : float
        The drift of the price.
    kappa : float
        The rate of mean reversion of the variance.
    theta : float
        The long-run variance.
    xi : float
        The volatility of the variance.
    rho : float
        The correlation of the two Brownian motions, in ``[-1, 1]``.
    T : float
        The horizon (positive).
    n_steps : int
        The number of steps.
    n_paths : int
        The number of paths.
    method : {'euler', 'milstein'}, default 'euler'
        Euler-Maruyama or Milstein (the Milstein terms on both the price and the variance).
    random_state : int or None, default None
        The seed of the counter-based streams; None uses 0.
    numeric_mode : {'identical', 'fast'} or None, default None
        Numeric mode.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Returns
    -------
    Array of shape (n_paths, n_steps + 1, 2), float32
        The price (``[..., 0]``) and the variance (``[..., 1]``) of each path at ``0, dt, ..., T``.

    Examples
    --------
    >>> from mojolearn import mcrisk
    >>> sv = mcrisk.simulate_heston(100.0, 0.04, 0.03, 2.0, 0.04, 0.3, -0.7, 1.0, 100, 2000, random_state=3)
    """
    return _NATIVE(None, _OP_SDE, (_HESTON, method, S0, v0, mu, 0.0, kappa, theta, xi, rho, T, n_steps, n_paths,
                                   random_state, numeric_mode, device), _NATIVE_CONTEXT)


def mc_european(flag, S, K, T, r, sigma, q=0.0, *, n_paths=100000, antithetic=False, random_state=None,
                numeric_mode=None, device=None):
    """Monte Carlo price of a European option under geometric Brownian motion.

    The terminal price is sampled exactly; the price is the mean discounted payoff,
    summed in a fixed order, so it is the same on every device.

    Parameters
    ----------
    flag : {'c', 'p'}
        Call or put.
    S, K, T, r, sigma : float
        Spot, strike, time to expiry in years, risk-free rate and volatility.
    q : float, default 0.0
        Continuous dividend yield.
    n_paths : int, default 100000
        The number of paths (even with ``antithetic=True``).
    antithetic : bool, default False
        Pair every path with its antithetic path (the normals negated).
    random_state : int or None, default None
        The seed of the counter-based streams; None uses 0.
    numeric_mode : {'identical', 'fast'} or None, default None
        Numeric mode.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Returns
    -------
    SimpleNamespace
        ``price``, its standard error ``stderr`` and ``n_paths``.

    Examples
    --------
    >>> from mojolearn import mcrisk
    >>> res = mcrisk.mc_european("c", 100.0, 100.0, 1.0, 0.05, 0.2, n_paths=200000, random_state=11)
    >>> res.price, res.stderr
    """
    return _NATIVE(None, _OP_PRICE, (_EUROPEAN, flag, S, K, T, r, sigma, q, None, None, None, 1, n_paths, antithetic,
                                     random_state, _SimpleNamespace, numeric_mode, device), _NATIVE_CONTEXT)


def mc_asian(flag, S, K, T, r, sigma, q=0.0, *, average="arithmetic", n_steps=252, n_paths=100000, antithetic=False,
             random_state=None, numeric_mode=None, device=None):
    """Monte Carlo price of an Asian (average-price) option under geometric Brownian motion.

    The average is over the ``n_steps`` equally spaced monitoring dates after the start.

    Parameters
    ----------
    flag : {'c', 'p'}
        Call or put on the average.
    S, K, T, r, sigma : float
        Spot, strike, time to expiry in years, risk-free rate and volatility.
    q : float, default 0.0
        Continuous dividend yield.
    average : {'arithmetic', 'geometric'}, default 'arithmetic'
        The kind of average.
    n_steps : int, default 252
        The number of monitoring dates.
    n_paths : int, default 100000
        The number of paths.
    antithetic : bool, default False
        Pair every path with its antithetic path.
    random_state : int or None, default None
        The seed of the counter-based streams; None uses 0.
    numeric_mode : {'identical', 'fast'} or None, default None
        Numeric mode.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Returns
    -------
    SimpleNamespace
        ``price``, ``stderr`` and ``n_paths``.

    Examples
    --------
    >>> from mojolearn import mcrisk
    >>> mcrisk.mc_asian("c", 100.0, 100.0, 1.0, 0.05, 0.2, n_steps=52, random_state=5).price
    """
    return _NATIVE(None, _OP_PRICE, (_ASIAN, flag, S, K, T, r, sigma, q, None, average, None, n_steps, n_paths,
                                     antithetic, random_state, _SimpleNamespace, numeric_mode, device),
                   _NATIVE_CONTEXT)


def mc_barrier(flag, S, K, T, r, sigma, barrier, barrier_type, q=0.0, *, rebate=0.0, n_steps=252, n_paths=100000,
               antithetic=False, random_state=None, numeric_mode=None, device=None):
    """Monte Carlo price of a discretely monitored barrier option under geometric Brownian motion.

    The barrier is checked at the start and at each of the ``n_steps`` monitoring dates;
    touching the barrier counts as crossing it.

    Parameters
    ----------
    flag : {'c', 'p'}
        Call or put.
    S, K, T, r, sigma : float
        Spot, strike, time to expiry in years, risk-free rate and volatility.
    barrier : float
        The barrier level.
    barrier_type : {'up-and-out', 'up-and-in', 'down-and-out', 'down-and-in'}
        The kind of barrier.
    q : float, default 0.0
        Continuous dividend yield.
    rebate : float, default 0.0
        Paid at expiry when a knock-out option is knocked out, or a knock-in option is
        never knocked in.
    n_steps : int, default 252
        The number of monitoring dates.
    n_paths : int, default 100000
        The number of paths.
    antithetic : bool, default False
        Pair every path with its antithetic path.
    random_state : int or None, default None
        The seed of the counter-based streams; None uses 0.
    numeric_mode : {'identical', 'fast'} or None, default None
        Numeric mode.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Returns
    -------
    SimpleNamespace
        ``price``, ``stderr`` and ``n_paths``.

    Examples
    --------
    >>> from mojolearn import mcrisk
    >>> mcrisk.mc_barrier("c", 100.0, 100.0, 1.0, 0.05, 0.2, 130.0, "up-and-out", random_state=2).price
    """
    return _NATIVE(None, _OP_PRICE, (_BARRIER, flag, S, K, T, r, sigma, q, barrier, barrier_type, rebate, n_steps,
                                     n_paths, antithetic, random_state, _SimpleNamespace, numeric_mode, device),
                   _NATIVE_CONTEXT)


def mc_american(flag, S, K, T, r, sigma, q=0.0, *, n_steps=50, n_paths=100000, antithetic=False, random_state=None,
                numeric_mode=None, device=None):
    """Price of an American option by least-squares Monte Carlo (Longstaff and Schwartz).

    The option may be exercised at each of the ``n_steps`` equally spaced dates. Going
    back from expiry, the continuation value of the in-the-money paths is regressed on
    ``1, S/K, (S/K)^2`` and a path exercises when its payoff is strictly above the
    fitted continuation. The regression sums are taken in a fixed order, so every
    exercise decision, and the price, is the same on every device.

    Parameters
    ----------
    flag : {'c', 'p'}
        Call or put.
    S, K, T, r, sigma : float
        Spot, strike, time to expiry in years, risk-free rate and volatility.
    q : float, default 0.0
        Continuous dividend yield.
    n_steps : int, default 50
        The number of exercise dates (at least 2).
    n_paths : int, default 100000
        The number of paths.
    antithetic : bool, default False
        Pair every path with its antithetic path.
    random_state : int or None, default None
        The seed of the counter-based streams; None uses 0.
    numeric_mode : {'identical', 'fast'} or None, default None
        Numeric mode.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Returns
    -------
    SimpleNamespace
        ``price``, ``stderr`` and ``n_paths``. When exercising immediately pays more than
        the estimate, the price is that payoff and ``stderr`` is 0.

    Examples
    --------
    >>> from mojolearn import mcrisk
    >>> mcrisk.mc_american("p", 100.0, 100.0, 1.0, 0.06, 0.2, n_paths=50000, random_state=4).price
    """
    return _NATIVE(None, _OP_AMERICAN, (flag, S, K, T, r, sigma, q, n_steps, n_paths, antithetic, random_state,
                                        _SimpleNamespace, numeric_mode, device), _NATIVE_CONTEXT)



def var_es(pnl, confidence=0.99, *, numeric_mode=None, device=None):
    """Historical value at risk and expected shortfall of a P&L sample.

    For ``n`` scenarios the tail holds the ``k = max(1, floor(n (1 - confidence)))``
    worst ones. The value at risk is the ``k``-th smallest P&L, negated; the expected
    shortfall is the mean of the ``k`` smallest P&L, negated (Acerbi and Tasche). Both
    are positive for a loss. The ``k``-th smallest value is found exactly, and tied
    values at the quantile count as often as the tail has room for.

    Parameters
    ----------
    pnl : array-like of shape (n,) or (n, m)
        P&L per scenario (a gain is positive), for one portfolio or for ``m`` of them.
    confidence : float, default 0.99
        The confidence level, in (0, 1).
    numeric_mode : {'identical', 'fast'} or None, default None
        Numeric mode; None uses the process default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Returns
    -------
    SimpleNamespace
        ``value_at_risk`` and ``expected_shortfall`` (floats for a 1-D ``pnl``, arrays of
        shape ``(m,)`` otherwise) and the tail size ``k``.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import mcrisk
    >>> pnl = np.random.default_rng(0).normal(0.0, 1.0, 10000).astype(np.float32)
    >>> r = mcrisk.var_es(pnl, 0.99)
    """
    return _NATIVE(None, _OP_VAR, (pnl, confidence, 0, _SimpleNamespace, numeric_mode, device), _NATIVE_CONTEXT)


def value_at_risk(pnl, confidence=0.99, *, numeric_mode=None, device=None):
    """Historical value at risk of a P&L sample: the ``k``-th worst P&L, negated.

    See :func:`var_es` for the definition and the parameters.

    Returns
    -------
    float or Array of shape (m,), float32
        The value at risk (positive for a loss).

    Examples
    --------
    >>> from mojolearn import mcrisk
    >>> mcrisk.value_at_risk([-3.0, 1.0, -1.0, 2.0, 0.5], 0.8)
    """
    return _NATIVE(None, _OP_VAR, (pnl, confidence, 1, _SimpleNamespace, numeric_mode, device), _NATIVE_CONTEXT)


def expected_shortfall(pnl, confidence=0.99, *, numeric_mode=None, device=None):
    """Historical expected shortfall of a P&L sample: the mean of the ``k`` worst P&L, negated.

    See :func:`var_es` for the definition and the parameters.

    Returns
    -------
    float or Array of shape (m,), float32
        The expected shortfall (positive for a loss).

    Examples
    --------
    >>> from mojolearn import mcrisk
    >>> mcrisk.expected_shortfall([-3.0, 1.0, -1.0, 2.0, 0.5], 0.6)
    """
    return _NATIVE(None, _OP_VAR, (pnl, confidence, 2, _SimpleNamespace, numeric_mode, device), _NATIVE_CONTEXT)


def monte_carlo_var(weights, mean, cov, confidence=0.99, *, n_scenarios=100000, distribution="normal", df=None,
                    random_state=None, return_pnl=False, numeric_mode=None, device=None):
    """Monte Carlo value at risk and expected shortfall of a linear portfolio.

    Scenario ``i`` draws the risk-factor changes from a multivariate normal (or Student t
    with ``df`` degrees of freedom) with the given mean and covariance; its P&L is
    ``weights @ x_i``. The value at risk and the expected shortfall of the simulated P&L
    are then those of :func:`var_es`.

    Parameters
    ----------
    weights : array-like of shape (m,)
        The portfolio's exposure to each risk factor.
    mean : array-like of shape (m,)
        The mean change of each risk factor over the horizon.
    cov : array-like of shape (m, m)
        The covariance of the changes (positive definite).
    confidence : float, default 0.99
        The confidence level, in (0, 1).
    n_scenarios : int, default 100000
        The number of simulated scenarios.
    distribution : {'normal', 't'}, default 'normal'
        The distribution of the changes.
    df : float, optional
        The degrees of freedom of the Student t (required for ``distribution='t'``).
    random_state : int or None, default None
        The seed of the counter-based streams; None uses 0.
    return_pnl : bool, default False
        Also return the simulated P&L.
    numeric_mode : {'identical', 'fast'} or None, default None
        Numeric mode.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Returns
    -------
    SimpleNamespace
        ``value_at_risk``, ``expected_shortfall``, the tail size ``k`` and, with
        ``return_pnl=True``, the simulated ``pnl`` (shape ``(n_scenarios,)``).

    Raises
    ------
    ValueError
        For mismatched shapes, a non-finite input, or a covariance that is not positive
        definite.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import mcrisk
    >>> cov = np.array([[0.04, 0.01], [0.01, 0.09]], dtype=np.float32)
    >>> r = mcrisk.monte_carlo_var([1.0, 0.5], [0.0, 0.0], cov, 0.975, random_state=8)
    """
    return _NATIVE(None, _OP_MCVAR, (weights, mean, cov, confidence, n_scenarios, distribution, df, random_state,
                                     return_pnl, _SimpleNamespace, numeric_mode, device), _NATIVE_CONTEXT)


def stress_test(positions, scenarios, *, numeric_mode=None, device=None):
    """P&L of positions under stress scenarios.

    Parameters
    ----------
    positions : array-like of shape (m,)
        The exposure to each risk factor.
    scenarios : array-like of shape (n_scenarios, m)
        The shock to each risk factor in each scenario.
    numeric_mode : {'identical', 'fast'} or None, default None
        Numeric mode.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Returns
    -------
    Array of shape (n_scenarios,), float32
        ``scenarios @ positions``, each sum taken in the order of the risk factors.

    Examples
    --------
    >>> from mojolearn import mcrisk
    >>> mcrisk.stress_test([1.0, -2.0], [[-0.1, 0.05], [0.2, 0.0]])
    """
    return _NATIVE(None, _OP_STRESS, (positions, scenarios, numeric_mode, device), _NATIVE_CONTEXT)



class _Copula(_CheckMixin):
    # glue: the parameters as given; every method is one native call, the door admits and prepares them.
    # `digest_` / `training_digest_` (CheckMixin, lane cov-nf-b 2026-12-01): a copula has no fit, its parameters
    # decide every answer, so it counts as fitted from construction (`_mojolearn_fitted`, the flag `is_fitted` and
    # the digest walk read) and its digest hashes the parameters (_digest_rows_mcrisk.py). One flag write per
    # construction; no call reads it.
    _FAMILY = -1

    def __init__(self, k_dim=2, *, numeric_mode=None, device=None):
        self._mojolearn_fitted = True
        self.k_dim = k_dim
        self.corr = None
        self.theta = None
        self.df = None
        self.numeric_mode = numeric_mode
        self.device = device

    def _call(self, task, data=None, nobs=None, random_state=None, args=()):
        return _NATIVE(None, _OP_COPULA, (self._FAMILY, task, self.k_dim, self.corr, self.theta, self.df, data, nobs,
                                          random_state, self.numeric_mode, self.device, args), _NATIVE_CONTEXT)

    def rvs(self, nobs=1, args=(), random_state=None):
        """Draw samples of the copula.

        Parameters
        ----------
        nobs : int, default 1
            The number of samples.
        args : tuple, default ()
            Parameters to use in place of the copula's own (as in statsmodels).
        random_state : int or None, default None
            The seed of the counter-based streams; None uses 0.

        Returns
        -------
        Array of shape (nobs, k_dim), float32
            Uniform margins with the copula's dependence.
        """
        return self._call(_COP_RVS, nobs=nobs, random_state=random_state, args=args)

    def logpdf(self, u, args=()):
        """The log density of the copula.

        Parameters
        ----------
        u : array-like of shape (n, k_dim) or (k_dim,)
            Points in the open unit cube.
        args : tuple, default ()
            Parameters to use in place of the copula's own.

        Returns
        -------
        float or Array of shape (n,), float32
            The log density at each point (NaN outside the open unit cube).
        """
        return self._call(_COP_LOGPDF, data=u, args=args)

    def pdf(self, u, args=()):
        """The density of the copula.

        Parameters
        ----------
        u : array-like of shape (n, k_dim) or (k_dim,)
            Points in the open unit cube.
        args : tuple, default ()
            Parameters to use in place of the copula's own.

        Returns
        -------
        float or Array of shape (n,), float32
            The density at each point.
        """
        return self._call(_COP_PDF, data=u, args=args)

    def fit_corr_param(self, data):
        """The copula parameter estimated from Kendall's tau of the data.

        Kendall's tau-b of each pair of columns is counted exactly; the parameter is its
        image under the family's tau relation (statsmodels' ``fit_corr_param``).

        Parameters
        ----------
        data : array-like of shape (n, k_dim)
            Observations (any margins: only their ranks matter).

        Returns
        -------
        float or Array of shape (k_dim, k_dim), float64
            The correlation (a matrix for more than two dimensions) of an elliptical
            copula, or theta of an Archimedean one.
        """
        return self._call(_COP_FIT, data=data)


class _ArchimedeanCopula(_Copula):
    def __init__(self, theta=None, k_dim=2, *, numeric_mode=None, device=None):
        super().__init__(k_dim, numeric_mode=numeric_mode, device=device)
        self.theta = theta

    def cdf(self, u, args=()):
        """The distribution function of the copula.

        Parameters
        ----------
        u : array-like of shape (n, k_dim) or (k_dim,)
            Points in the open unit cube.
        args : tuple, default ()
            ``(theta,)`` to use in place of the copula's own.

        Returns
        -------
        float or Array of shape (n,), float32
            ``C(u)`` at each point.
        """
        return self._call(_COP_CDF, data=u, args=args)


class GaussianCopula(_Copula):
    """The Gaussian copula.

    Follows ``statsmodels.distributions.copula.api.GaussianCopula``.

    Parameters
    ----------
    corr : float or array-like of shape (k_dim, k_dim), optional
        The correlation (a scalar for two dimensions). None is the identity.
    k_dim : int, default 2
        The dimension.
    numeric_mode : {'identical', 'fast'} or None, default None
        Numeric mode.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Examples
    --------
    >>> from mojolearn import mcrisk
    >>> u = mcrisk.GaussianCopula(corr=0.6).rvs(1000, random_state=1)
    """
    _FAMILY = 0

    def __init__(self, corr=None, k_dim=2, *, numeric_mode=None, device=None):
        super().__init__(k_dim, numeric_mode=numeric_mode, device=device)
        self.corr = corr


class StudentTCopula(_Copula):
    """The Student t copula.

    Follows ``statsmodels.distributions.copula.api.StudentTCopula``.

    Parameters
    ----------
    corr : float or array-like of shape (k_dim, k_dim), optional
        The correlation (a scalar for two dimensions). None is the identity.
    df : float
        The degrees of freedom (positive).
    k_dim : int, default 2
        The dimension.
    numeric_mode : {'identical', 'fast'} or None, default None
        Numeric mode.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Examples
    --------
    >>> from mojolearn import mcrisk
    >>> mcrisk.StudentTCopula(corr=0.5, df=4.0).logpdf([0.2, 0.3])
    """
    _FAMILY = 1

    def __init__(self, corr=None, df=None, k_dim=2, *, numeric_mode=None, device=None):
        super().__init__(k_dim, numeric_mode=numeric_mode, device=device)
        self.corr = corr
        self.df = df


class ClaytonCopula(_ArchimedeanCopula):
    """The Clayton copula, ``C(u) = (sum u_i^-theta - k_dim + 1)^(-1/theta)``.

    Follows ``statsmodels.distributions.copula.api.ClaytonCopula`` for ``theta > 0``.
    Sampling, the density and the distribution function are available in any dimension.

    Parameters
    ----------
    theta : float
        The dependence parameter (positive).
    k_dim : int, default 2
        The dimension.
    numeric_mode : {'identical', 'fast'} or None, default None
        Numeric mode.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Examples
    --------
    >>> from mojolearn import mcrisk
    >>> u = mcrisk.ClaytonCopula(theta=2.0, k_dim=3).rvs(500, random_state=2)
    """
    _FAMILY = 2


class GumbelCopula(_ArchimedeanCopula):
    """The Gumbel copula, ``C(u) = exp(-(sum (-log u_i)^theta)^(1/theta))``.

    Follows ``statsmodels.distributions.copula.api.GumbelCopula`` (``theta >= 1``).
    Sampling is available in any dimension; the density, the distribution function and
    the fit are bivariate.

    Parameters
    ----------
    theta : float
        The dependence parameter (at least 1).
    k_dim : int, default 2
        The dimension.
    numeric_mode : {'identical', 'fast'} or None, default None
        Numeric mode.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Examples
    --------
    >>> from mojolearn import mcrisk
    >>> mcrisk.GumbelCopula(theta=1.5).cdf([0.4, 0.7])
    """
    _FAMILY = 3


class FrankCopula(_ArchimedeanCopula):
    """The Frank copula.

    Follows ``statsmodels.distributions.copula.api.FrankCopula``. Any nonzero ``theta``
    gives the density and the distribution function (a negative ``theta`` is negative
    dependence); sampling needs ``theta > 0`` and is available in any dimension; the
    density, the distribution function and the fit are bivariate.

    Parameters
    ----------
    theta : float
        The dependence parameter (nonzero; positive for sampling).
    k_dim : int, default 2
        The dimension.
    numeric_mode : {'identical', 'fast'} or None, default None
        Numeric mode.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Examples
    --------
    >>> from mojolearn import mcrisk
    >>> mcrisk.FrankCopula(theta=5.0).pdf([[0.2, 0.25], [0.8, 0.1]])
    """
    _FAMILY = 4


# The compiled entry of this module's public functions: `x_mcrisk_call` of the family's host binding, connected once
# at import, with the family owners' shared admission context. Each public function is one native call; the door
# selects the binding.
from . import _backend, _native_family_bridge  # noqa: E402


def _connect():
    # glue: once, at import: (the family's entry, the shared context); without the binary the module stays importable
    # and the entry raises the reason when called
    from types import BuiltinFunctionType
    try:
        context = _native_family_bridge.shared_context()
        module = _backend.load_host_module("_mojolearn_mcrisk_host")  # import-time: the family's host binding
        entry = module.x_mcrisk_call
        if not isinstance(entry, BuiltinFunctionType):
            raise ImportError("mojolearn: _mojolearn_mcrisk_host requires the compiled x_mcrisk_call entry")
        return entry, context
    except ImportError as error:
        message = f"mojolearn: the option pricing and risk functions need the compiled host binding: {error}"

        def entry(*args):
            raise ModuleNotFoundError(message, name=getattr(error, "name", None))
        return entry, {"family_unavailable": str(error)}


_NATIVE, _NATIVE_CONTEXT = _connect()
_native_family_bridge.connect_bindings("_mojolearn_mcrisk")
from ._native_owner_lifetime import connect_owner_context as _connect_owner_context  # noqa: E402
_connect_owner_context(_NATIVE_CONTEXT)

__all__ = ["black_scholes", "black_scholes_merton", "delta", "gamma", "vega", "theta", "rho", "implied_volatility",
           "simulate_gbm", "simulate_ou", "simulate_heston", "mc_european", "mc_asian", "mc_barrier", "mc_american",
           "var_es", "value_at_risk", "expected_shortfall", "monte_carlo_var", "stress_test", "GaussianCopula",
           "StudentTCopula", "ClaytonCopula", "GumbelCopula", "FrankCopula"]
