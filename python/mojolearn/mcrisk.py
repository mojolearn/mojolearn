# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# Maintainer notes (lane nf-montecarlo, 2026-12-01): every public function below is ONE native call,
# `_NATIVE(None, op, args, _NATIVE_CONTEXT)`: the compiled entry `x_mcrisk_call` of the family's host binding
# (bindings/mcrisk_family_door.mojo; the door bindings/mcrisk_native_door.mojo) admits the arguments, makes every
# refusal, selects the binding that runs the call (`_mojolearn_mcrisk`, or its CPU column `_mojolearn_mcrisk_host` for
# device="cpu") and runs its table with the GIL released. Python here only forwards the arguments; the operation
# words are the door's MCRISK_OPN_* (bindings/mcrisk_opnames.mojo), the output codes mcrisk/bs.mojo BS_*.
"""Option pricing and risk: closed-form Black-Scholes prices, Greeks and implied volatility.

The closed-form functions follow ``py_vollib``: :func:`black_scholes` and
:func:`black_scholes_merton` give the price of a European call (``flag='c'``) or put
(``flag='p'``), and :func:`delta`, :func:`gamma`, :func:`vega`, :func:`theta` and
:func:`rho` its analytical Greeks with py_vollib's units (vega and rho per one
percentage point, theta per calendar day). :func:`implied_volatility` inverts the price
for the volatility.

Every function takes scalars or arrays; inputs of one element are broadcast against
the others, and every array input must have the same shape. Computation is float32.
In ``identical`` mode the results are the same bits on every supported device.

Examples
--------
>>> from mojolearn import mcrisk
>>> mcrisk.black_scholes("c", 100.0, 100.0, 1.0, 0.05, 0.2)
>>> mcrisk.implied_volatility(10.45, 100.0, 100.0, 1.0, 0.05, "c")
"""

# The operation words of `x_mcrisk_call` (bindings/mcrisk_opnames.mojo MCRISK_OPN_*): one literal table.
_OP_BS = 0
_OP_IV = 1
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

__all__ = ["black_scholes", "black_scholes_merton", "delta", "gamma", "vega", "theta", "rho", "implied_volatility"]
