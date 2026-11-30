# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""MaxAbsScaler and the import-time connection of its native owner (bindings: x_prep, the prep host).

Moved whole out of `_expansion_prep.py` (lane py-algo-b, 2026-11-28); `_expansion_prep` and
`mojolearn.MaxAbsScaler` still name this class.
"""
from ._prep_common import _PrepBase, _sklearn_tags
from ._feature_names import names_rule, ONE_TO_ONE

__all__ = ["MaxAbsScaler"]


class MaxAbsScaler(_PrepBase):
    """Scale each feature by its maximum absolute value.

    Follows scikit-learn's ``MaxAbsScaler``: each column is divided by the largest absolute value among
    its non-NaN entries, so the result lies in ``[-1, 1]``. NaN values are kept as NaN by transform. A
    column of zeros is scaled by one. Input and output are float32.

    In `identical` mode, mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs.

    Parameters
    ----------
    copy : bool, default True
        Accepted for scikit-learn compatibility; transform always returns a new array.
    numeric_mode : {"fast", "identical"} or None, default None
        Numeric mode; None uses the library default.

    Attributes
    ----------
    max_abs_ : array of shape (n_features,)
        Per-column maximum absolute value.
    scale_ : array of shape (n_features,)
        Per-column divisor (``max_abs_``, with zeros replaced by one).
    ``n_features_in_`` : int
        Number of columns seen in fit.
    n_samples_seen_ : int
        Number of rows seen in fit.
    numeric_mode_ : str
        Numeric mode the estimator was fitted in; transform runs in the same mode.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> X = np.random.default_rng(0).standard_normal((1000, 8)).astype(np.float32)
    >>> Xt = mojolearn.MaxAbsScaler().fit_transform(X)
    """
    # scikit-learn tags, read by `_mode.sklearn_tags`
    _sklearn_input_tags = {"allow_nan": True}
    _parameters = ("copy", "numeric_mode", "device")

    _mojolearn_native_public = True
    #: This class takes `device=`: the check builds its other side as the same
    #: estimator on the other device, in this process (`_check_both.on_device`).
    _mojolearn_device = True
    #: The member ABI mark (family 35 Prep, kind 1): model selection and the
    #: meta-estimators run this class through its native member entry
    #: (core/prep_member.mojo).
    _mojolearn_member = (35, 1)

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        _register_maxabs_scaler(cls, _MAXABS_CONTEXT)

    #: Output names, scikit-learn's (bindings/feature_names_pack.mojo); with it the class has `set_output`.
    get_feature_names_out = names_rule(ONE_TO_ONE)

    def __init__(self, *, copy=True, numeric_mode=None, device=None):
        # `device` alone is checked here: an unknown value, and 'gpu' on a CPU-only installation,
        # are refused in words. None is this installation's device.
        return _MAXABS_CALL(self, "init", (copy, numeric_mode, device), _MAXABS_CONTEXT)

    def vendor_used(self):
        """The backend this scaler runs on.

        Returns
        -------
        str
            ``'metal'``, ``'cuda'``, ``'hip'`` or ``'cpu'``, read from the compiled
            binary the scaler uses.
        """
        return _MAXABS_CALL(self, "vendor_used", (), _MAXABS_CONTEXT)

    def numeric_mode_used(self):
        """The numeric mode this scaler runs in.

        Returns
        -------
        str
            ``'identical'`` or ``'fast'``, read from the compiled binary the
            scaler uses, not from the argument it was given.
        """
        return _MAXABS_CALL(self, "numeric_mode_used", (), _MAXABS_CONTEXT)

    def get_params(self, deep=True):
        """Return this scaler's constructor parameters as a dictionary."""
        return _MAXABS_CALL(self, "get_params", (deep,), _MAXABS_CONTEXT)

    def set_params(self, **params):
        """Set constructor parameters and return this scaler."""
        return _MAXABS_CALL(self, "set_params", (params,), _MAXABS_CONTEXT)

    def __sklearn_tags__(self):
        return _sklearn_tags(self)

    def __sklearn_is_fitted__(self):
        return _MAXABS_CALL(self, "is_fitted", (), _MAXABS_CONTEXT)

    def fit(self, X, y=None):
        """Learn per-feature absolute maxima from two-dimensional X; return self.

        y is accepted for pipeline compatibility. NaNs in X are ignored when
        learning each feature's maximum.
        """
        return _MAXABS_CALL(self, "fit", (X, y), _MAXABS_CONTEXT)

    def fit_transform(self, X, y=None, **fit_params):
        """Fit on X and return a new float32 array of scaled features."""
        return _MAXABS_CALL(self, "fit_transform", (X, y, fit_params), _MAXABS_CONTEXT)

    def transform(self, X):
        """Return X divided by the learned scales, preserving NaN entries."""
        return _MAXABS_CALL(self, "transform", (X,), _MAXABS_CONTEXT)


# Import-time metadata connection; public operations hand off once to Mojo.
from ._native_maxabs_bridge import connect as _connect_maxabs_scaler
from ._native_scaler_bridge import register_subclass as _register_maxabs_scaler
_MAXABS_CALL, _MAXABS_CONTEXT = _connect_maxabs_scaler(MaxAbsScaler)
