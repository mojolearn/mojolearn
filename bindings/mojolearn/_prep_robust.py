# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""RobustScaler and the import-time connection of its native owner (bindings: x_prep, the prep host).

Moved whole out of `_expansion_prep.py` (lane py-algo-b, 2026-11-28); `_expansion_prep` and
`mojolearn.RobustScaler` still name this class.
"""
from ._prep_common import _PrepBase, _X_PREP2_QSELECT, _native_robust_method, _sklearn_tags
from ._feature_names import names_rule, ONE_TO_ONE

__all__ = ["RobustScaler"]


# ---------------------------------------------------------------- scalers
# A scale below 10 * float32 eps is one (sklearn's `_handle_zeros_in_scale`);
# unit_variance divides the scale by norm.ppf(q_max) - norm.ppf(q_min), with
# norm.ppf by Acklam's approximation in float32 refined by one Newton step on the
# float32 normal cdf (x_prep/transform.mojo `norm_ppf_newton`).
class RobustScaler(_PrepBase):
    """Scale features by the median and the interquantile range.

    Follows scikit-learn's ``RobustScaler``. Each column is centered by its median and divided by the
    range between the ``quantile_range`` percentiles, computed with numpy's linear percentile over the
    non-NaN entries. NaN values are ignored during fit and kept as NaN by transform. A scale smaller than
    ten float32 epsilons is replaced by one. Input and output are float32.

    In `identical` mode, Mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs.

    Parameters
    ----------
    with_centering : bool, default True
        Subtract the median before scaling.
    with_scaling : bool, default True
        Divide by the interquantile range.
    quantile_range : tuple of float, default (25.0, 75.0)
        ``(q_min, q_max)`` percentiles, with ``0 <= q_min <= q_max <= 100``; otherwise fit raises
        ``ValueError``.
    copy : bool, default True
        Accepted for scikit-learn compatibility; transform always returns a new array.
    unit_variance : bool, default False
        Also divide the scale by ``norm.ppf(q_max) - norm.ppf(q_min)``, so that normally distributed
        data ends with unit variance. Requires ``0 < q_min < q_max < 100`` (``ValueError`` otherwise).
    numeric_mode : {"fast", "identical"} or None, default None
        Numeric mode; None uses the library default.

    Attributes
    ----------
    center_ : array of shape (n_features,) or None
        Per-column median, or None when ``with_centering=False``.
    scale_ : array of shape (n_features,) or None
        Per-column scale, or None when ``with_scaling=False``.
    ``n_features_in_`` : int
        Number of columns seen in fit.
    numeric_mode_ : str
        Numeric mode the estimator was fitted in; transform runs in the same mode.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> X = np.random.default_rng(0).random((1000, 8), dtype=np.float32)
    >>> Xt = mojolearn.RobustScaler().fit_transform(X)
    """
    # scikit-learn tags, read by `_mode.sklearn_tags`
    _sklearn_input_tags = {"allow_nan": True}
    _parameters = ("with_centering", "with_scaling", "quantile_range", "copy", "unit_variance", "numeric_mode", "device")
    #: This class takes `device=`: the check builds its other side as the same
    #: estimator on the other device, in this process (`_check_both.on_device`).
    _mojolearn_device = True
    #: The member ABI mark (family 35 Prep, kind 0): model selection and the
    #: meta-estimators run this class through its native member entry
    #: (core/prep_member.mojo).
    _mojolearn_member = (35, 0)

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        _register_robust_scaler(cls, _ROBUST_CONTEXT)

    #: Output names, scikit-learn's (bindings/feature_names_pack.mojo); with it the class has `set_output`.
    get_feature_names_out = names_rule(ONE_TO_ONE)

    def __init__(self, *, with_centering=True, with_scaling=True, quantile_range=(25.0, 75.0), copy=True,
                 unit_variance=False, numeric_mode=None, device=None):
        # `device` alone is checked here: an unknown value, and 'gpu' on a CPU-only installation,
        # are refused in words. None is this installation's device.
        return _ROBUST_CALL(self, "init", (with_centering, with_scaling, quantile_range, copy, unit_variance, numeric_mode,
                                           device), _ROBUST_CONTEXT)

    def vendor_used(self):
        """The backend this scaler runs on.

        Returns
        -------
        str
            ``'metal'``, ``'cuda'``, ``'hip'`` or ``'cpu'``, read from the compiled
            binary the scaler uses.
        """
        return _ROBUST_CALL(self, "vendor_used", (), _ROBUST_CONTEXT)

    def numeric_mode_used(self):
        """The numeric mode this scaler runs in.

        Returns
        -------
        str
            ``'identical'`` or ``'fast'``, read from the compiled binary the
            scaler uses, not from the argument it was given.
        """
        return _ROBUST_CALL(self, "numeric_mode_used", (), _ROBUST_CONTEXT)

    def get_params(self, deep=True):
        """Return this scaler's constructor parameters as a dictionary."""
        return _ROBUST_CALL(self, "get_params", (deep,), _ROBUST_CONTEXT)

    def set_params(self, **params):
        """Set constructor parameters and return this scaler."""
        return _ROBUST_CALL(self, "set_params", (params,), _ROBUST_CONTEXT)

    def __sklearn_tags__(self):
        # scikit-learn tag metadata is built in the Python compatibility
        # layer; no native code calls into tag handling.
        return _sklearn_tags(self)

    def __sklearn_is_fitted__(self):
        return _ROBUST_CALL(self, "is_fitted", (), _ROBUST_CONTEXT)

    @_native_robust_method
    def fit(self, X, y=None):
        """Learn the feature medians and interquantile scales from X; return self."""
        return _ROBUST_CALL(self, "fit", (X, y), _ROBUST_CONTEXT)

    @_native_robust_method
    def fit_transform(self, X, y=None, **fit_params):
        """Fit on X and return a new float32 array of scaled features."""
        return _ROBUST_CALL(self, "fit_transform", (X, y, fit_params), _ROBUST_CONTEXT)

    @_native_robust_method
    def transform(self, X):
        """Return X centered and scaled by the learned feature statistics."""
        return _ROBUST_CALL(self, "transform", (X,), _ROBUST_CONTEXT)


# Import-time native metadata; the public operations hand off once to Mojo.
from ._native_robust_bridge import connect as _connect_robust_scaler
from ._native_scaler_bridge import register_subclass as _register_robust_scaler
_ROBUST_CALL, _ROBUST_CONTEXT = _connect_robust_scaler(RobustScaler, _X_PREP2_QSELECT)
