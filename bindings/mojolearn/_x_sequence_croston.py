# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Croston forecasters for intermittent demand: CrostonClassic,
CrostonOptimized and CrostonSBA, following statsforecast's models of the same
names. Each series is fitted on the GPU."""
from ._optional_numpy import require_numpy
from ._mode import ParamsMixin
from . import _digest_rows_series  # noqa: F401 - the forecasters' digest rows (lane py-tables-1)
np = require_numpy('_x_sequence_croston')

from . import _native_xseq_bridge

# Package-import connection: fit and predict are ONE call each into the
# compiled owner (bindings/xseq_forecast_native_door.mojo).
_XSEQ, _XSEQ_CONTEXT = _native_xseq_bridge.connect()


class _Croston(ParamsMixin):
    """Shared fit/predict for the Croston variants (one series per GPU thread,
    `sequence/croston.mojo`)."""
    _VARIANT = 0
    #: Kernel and Permutation SHAP (bindings/trees_agnostic_native_door.mojo) refuse a forecaster: its predict takes
    #: a horizon or time points, not feature rows X (shap's own explainers call model(X) and fail the same way).
    _mojolearn_explained = "forecaster"

    # Every public method is one native call whose owner does the whole
    # lifecycle (fit bookkeeping and the NotFittedError of predict in
    # bindings/xseq_forecast_native_door.mojo), so no `_mode` class-creation wrappers are installed.
    _mojolearn_native_public = True
    #: fit and predict run on the estimator's device, resolved once into its
    #: one native route (bindings/xseq_native_common_door.mojo `xseq_route`).
    _mojolearn_device = True

    def __init__(self, alias=None, numeric_mode=None):
        _XSEQ(self, "croston_initialize", (alias, numeric_mode), _XSEQ_CONTEXT)

    def vendor_used(self):
        """The backend this forecaster runs on.

        Returns
        -------
        str
            ``'cpu'`` for a ``device="cpu"`` forecaster, otherwise this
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

    def fit(self, y, X=None):
        """Fit one series or a batch of series.

        Parameters
        ----------
        y : array-like of shape (n_obs,) or (batch_size, n_obs)
            The demand series, float32. One row per series for a batch.
        X : None
            Exogenous regressors are not supported; anything other than
            None raises NotImplementedError.

        Returns
        -------
        self
            The fitted model, with ``mean_`` set.

        Raises
        ------
        ValueError
            If a float64 value is outside float32's range.
        ValueError
            If a series has no observations.
        """
        return _XSEQ(self, "croston_fit", (y, X), _XSEQ_CONTEXT)

    def predict(self, h, X=None, level=None):
        """Forecast h steps ahead.

        The Croston forecast is flat: each series' fitted demand rate,
        repeated ``h`` times.

        Parameters
        ----------
        h : int
            Forecast horizon, ``h >= 0``.
        X : None
            Unused.
        level : None
            Prediction intervals are not supported; anything other than None
            raises NotImplementedError.

        Returns
        -------
        dict
            ``{"mean": forecasts}``, shaped ``(h,)`` for a single series or
            ``(batch_size, h)`` for a batch.
        """
        return _XSEQ(self, "croston_predict", (h, X, level), _XSEQ_CONTEXT)

    def forecast(self, y, h, X=None, X_future=None, level=None, fitted=False):
        """Fit ``y`` and forecast ``h`` steps in one call.

        Equivalent to ``fit(y).predict(h)``. ``fitted=True`` (in-sample
        fitted values) raises NotImplementedError.

        Returns
        -------
        dict
            ``{"mean": forecasts}``, as returned by :meth:`predict`.
        """
        return _XSEQ(self, "croston_forecast", (y, h, X, X_future, level, fitted), _XSEQ_CONTEXT)


class CrostonClassic(_Croston):
    """Croston's method for intermittent demand.

    Simple exponential smoothing (alpha 0.1) of the nonzero demands and of
    the intervals between them; the forecast is their ratio. Follows
    statsforecast's ``CrostonClassic``. ``fit`` takes one series or a batch
    of shape ``(batch_size, n_obs)``.

    Parameters
    ----------
    alias : str or None, default None
        A display name for the model, stored as ``alias``.
    numeric_mode : str or None, default None
        Numeric mode for this model (``'identical'``
        or ``'fast'``); None uses the process default (see
        :func:`mojolearn.set_numeric_mode`).

    Attributes
    ----------
    mean_ : ndarray of shape (batch_size,), float32
        The fitted demand rate of each series; the point forecast.

    Notes
    -----
    Input is float32: float64 inputs are converted to float32 once, with round-to-nearest-even; values outside float32's range are refused. Prediction intervals,
    fitted values and exogenous regressors are not supported and raise
    NotImplementedError.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> y = (rng.random(120) < 0.3).astype(np.float32) * rng.integers(1, 10, 120).astype(np.float32)
    >>> mojolearn.CrostonClassic().fit(y).predict(12)["mean"].shape
    (12,)
    """
    _VARIANT = 0


class CrostonOptimized(_Croston):
    """Croston's method with optimized smoothing parameters.

    As :class:`CrostonClassic`, but each smoothing parameter (for demands and
    for intervals) is chosen by golden-section search on [0.1, 0.3]. Follows
    statsforecast's ``CrostonOptimized``. ``fit`` takes one series or a batch
    of shape ``(batch_size, n_obs)``.

    Parameters
    ----------
    alias : str or None, default None
        A display name for the model, stored as ``alias``.
    numeric_mode : str or None, default None
        Numeric mode for this model (``'identical'``
        or ``'fast'``); None uses the process default (see
        :func:`mojolearn.set_numeric_mode`).

    Attributes
    ----------
    mean_ : ndarray of shape (batch_size,), float32
        The fitted demand rate of each series; the point forecast.

    Notes
    -----
    Input is float32: float64 inputs are converted to float32 once, with round-to-nearest-even; values outside float32's range are refused. Prediction intervals,
    fitted values and exogenous regressors are not supported and raise
    NotImplementedError.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> y = (rng.random(120) < 0.3).astype(np.float32) * rng.integers(1, 10, 120).astype(np.float32)
    >>> mojolearn.CrostonOptimized().fit(y).predict(12)["mean"].shape
    (12,)
    """
    _VARIANT = 1


class CrostonSBA(_Croston):
    """Syntetos-Boylan approximation (SBA) of Croston's method.

    The :class:`CrostonClassic` forecast multiplied by 0.95, which corrects
    Croston's bias. Follows statsforecast's ``CrostonSBA``. ``fit`` takes one
    series or a batch of shape ``(batch_size, n_obs)``.

    Parameters
    ----------
    alias : str or None, default None
        A display name for the model, stored as ``alias``.
    numeric_mode : str or None, default None
        Numeric mode for this model (``'identical'``
        or ``'fast'``); None uses the process default (see
        :func:`mojolearn.set_numeric_mode`).

    Attributes
    ----------
    mean_ : ndarray of shape (batch_size,), float32
        The fitted demand rate of each series; the point forecast.

    Notes
    -----
    Input is float32: float64 inputs are converted to float32 once, with round-to-nearest-even; values outside float32's range are refused. Prediction intervals,
    fitted values and exogenous regressors are not supported and raise
    NotImplementedError.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> y = (rng.random(120) < 0.3).astype(np.float32) * rng.integers(1, 10, 120).astype(np.float32)
    >>> mojolearn.CrostonSBA().fit(y).predict(12)["mean"].shape
    (12,)
    """
    _VARIANT = 2

# Last statement: connect this module's classes to the native full-reset
# set_params now that they exist. The package imports without NumPy, so it
# cannot connect them at `import mojolearn`.
from ._native_full_reset_params import connect_module as _connect_full_reset
_connect_full_reset(globals())
del _connect_full_reset

_native_xseq_bridge.register(xseq_croston_classes=((CrostonClassic, 0), (CrostonOptimized, 1), (CrostonSBA, 2)))
