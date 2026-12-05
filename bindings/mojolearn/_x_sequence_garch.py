# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""GARCH(p, o, q) volatility models, following the arch package's
``arch_model(..., vol='GARCH', dist='normal')``. Each series is fitted on the
GPU."""
from ._optional_numpy import require_numpy
from ._mode import ParamsMixin
from . import _digest_rows_series  # noqa: F401 - the forecasters' digest rows (lane py-tables-1)
np = require_numpy('_x_sequence_garch')

from . import _native_xseq_bridge

# Package-import connection: fit and predict are ONE call each into the
# compiled owner (bindings/xseq_forecast_native_door.mojo).
_XSEQ, _XSEQ_CONTEXT = _native_xseq_bridge.connect()


# Fitted on the GPU one series per thread (`sequence/garch.mojo`): arch's
# variance recursion, backcast, variance bounds, starting-value grid and
# Gaussian likelihood, maximised by statsforecast's Nelder-Mead inside arch's
# bounds.
class GARCH(ParamsMixin):
    """GARCH(p, o, q) conditional volatility model with normal errors.

    Fits a constant- or zero-mean GARCH model by Gaussian maximum
    likelihood, following the arch package's
    ``arch_model(y, mean='Constant'|'Zero', vol='GARCH', p=p, o=o, q=q,
    dist='normal')``: arch's variance recursion, backcast, variance bounds
    and starting values. ``o > 0`` adds asymmetric (GJR) terms. ``fit``
    takes one series of shape ``(n_obs,)`` or a batch of shape
    ``(batch_size, n_obs)``.

    Parameters
    ----------
    p : int, default 1
        Order of the lagged squared innovations (ARCH terms).
    o : int, default 0
        Order of the asymmetric innovations; needs ``p > 0``.
    q : int, default 1
        Order of the lagged conditional variance (GARCH terms).
    mean : {"Constant", "Zero"}, default "Constant"
        Mean model. Other arch mean models (AR, HAR, LS) raise
        NotImplementedError.
    dist : {"normal"}, default "normal"
        Error distribution; only ``"normal"`` is supported.
    power : float, default 2.0
        Only 2.0 is supported (TARCH/APARCH powers raise
        NotImplementedError).
    numeric_mode : str or None, default None
        Numeric mode for this model (``'identical'``
        or ``'fast'``); None uses the process default (see
        :func:`mojolearn.set_numeric_mode`).
    device : {None, "gpu", "cpu"}, default=None
        Where the model is fitted and forecasts. None uses this installation's
        device, ``"cpu"`` runs on the CPU and ``"gpu"`` requires a GPU
        installation. Other values raise ``ValueError``.

    Attributes
    ----------
    params_ : ndarray of shape (2 + p + o + q,) or (batch_size, 2 + p + o + q), float32
        ``mu, omega, alpha[1..p], gamma[1..o], beta[1..q]``.
    loglikelihood_ : float32 or ndarray of shape (batch_size,)
        Maximized Gaussian log-likelihood.
    n_iter_ : int64 or ndarray of shape (batch_size,)
        Nelder-Mead iterations used.
    conditional_volatility_ : ndarray of shape (n_obs,) or (batch_size, n_obs), float32
        Fitted conditional volatility.

    Raises
    ------
    ValueError
        If p, o or q is negative, all are zero, or ``o > 0`` with ``p == 0``.

    Notes
    -----
    Input is float32: float64 inputs are converted to float32 once, with round-to-nearest-even; values outside float32's range are refused. Rescaling is not
    supported: scale the data yourself if needed.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> r = np.random.default_rng(0).standard_normal(500).astype(np.float32)
    >>> model = mojolearn.GARCH(p=1, q=1).fit(r)
    >>> model.forecast(5).shape
    (5,)
    """

    # Every public method is one xseq_native_call; none needs a fitted
    # guard (the native forecast refuses an unfitted model itself), so no
    # `_mode` class-creation wrappers are installed.
    _mojolearn_native_public = True
    #: This class takes `device=`: the check builds its other side as the same
    #: estimator on the other device, in this process (`_check_both.on_device`).
    _mojolearn_device = True

    def __init__(self, p=1, o=0, q=1, mean="Constant", dist="normal", power=2.0, numeric_mode=None, device=None):
        _XSEQ(self, "garch_initialize", (p, o, q, mean, dist, power, numeric_mode, device), _XSEQ_CONTEXT)

    def vendor_used(self):
        """The backend this model runs on.

        Returns
        -------
        str
            ``'cpu'`` for a ``device="cpu"`` model, otherwise this
            installation's vendor (``'metal'``, ``'cuda'``, ``'hip'`` or
            ``'cpu'``), read from the compiled binary it uses.
        """
        return _XSEQ(self, "xseq_vendor_used", (), _XSEQ_CONTEXT)

    def numeric_mode_used(self):
        """The numeric mode this model runs in.

        Returns
        -------
        str
            ``'identical'`` or ``'fast'``, read from the compiled binary it
            uses, not from the argument it was given.
        """
        return _XSEQ(self, "xseq_numeric_mode_used", (), _XSEQ_CONTEXT)

    def fit(self, y, horizon=1):
        """Fit the model to one series or a batch of series.

        Parameters
        ----------
        y : array-like of shape (n_obs,) or (batch_size, n_obs)
            Returns (or other zero-centered data), float32, finite, at least
            10 observations per series.
        horizon : int, default 1
            Variance forecast horizon computed alongside the fit (at least 1).

        Returns
        -------
        self

        Raises
        ------
        ValueError
            If a float64 value is outside float32's range.
        ValueError
            If a series has fewer than 10 observations or ``y`` holds a
            non-finite value.
        """
        return _XSEQ(self, "garch_fit", (y, horizon), _XSEQ_CONTEXT)

    def forecast(self, horizon=1):
        """Analytic conditional variance forecasts.

        Parameters
        ----------
        horizon : int, default 1
            Number of steps ahead. A horizon longer than the one computed at
            fit refits the stored series.

        Returns
        -------
        ndarray of shape (horizon,) or (batch_size, horizon), float32
            Forecast conditional variances.
        """
        return _XSEQ(self, "garch_forecast", (horizon,), _XSEQ_CONTEXT)


_native_xseq_bridge.register(xseq_garch_classes=((GARCH, None),))
