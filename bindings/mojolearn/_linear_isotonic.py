# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""IsotonicRegression (x_linear/isotonic.mojo).

Its public name is held by `_expansion_linear.py` (and `isotonic.py`), which
imports this module; `_linear_common.py` holds the native owner.
"""
from ._mode import NumericModeMixin
from ._feature_names import names_rule, PREFIXED, AXIS_ONE
from ._linear_common import _BINDING, _XL_CALL, _XL_CONTEXT

# --------------------------------------------------------------- Isotonic
# Reference: scikit-learn sklearn/isotonic.py and sklearn/_isotonic.pyx;
# kernel x_linear/isotonic.mojo (sequential PAVA; interp1d-linear predict).


class IsotonicRegression(NumericModeMixin):
    """Isotonic regression: the best monotone fit of one feature.

    Follows scikit-learn's IsotonicRegression: fits a non-decreasing (or
    non-increasing) step function by pool-adjacent-violators and predicts
    by linear interpolation between its thresholds. ``X`` is 1-D or of
    shape (n_samples, 1); rows with zero weight are ignored.

    Parameters
    ----------
    y_min : float or None, default None
        Lower bound on the fitted values.
    y_max : float or None, default None
        Upper bound on the fitted values.
    increasing : bool or 'auto', default True
        Direction of the fit; 'auto' uses the sign of Spearman's rank
        correlation of ``X`` and ``y``.
    out_of_bounds : {'nan', 'clip', 'raise'}, default 'nan'
        Prediction outside the training range of ``X``: NaN, the nearest
        end value, or a ValueError.
    numeric_mode : str or None, default None
        Numeric mode for this model (``'identical'``
        or ``'fast'``); None uses the process
        default (see :func:`mojolearn.set_numeric_mode`).

    Attributes
    ----------
    increasing_ : bool
        Direction used by the fit.
    X_min_ : float
        Smallest training ``X``.
    X_max_ : float
        Largest training ``X``.
    X_thresholds_ : float32 array of shape (n_thresholds,)
        Increasing ``X`` values of the interpolation knots.
    y_thresholds_ : float32 array of shape (n_thresholds,)
        Fitted values at ``X_thresholds_``.
    n_features_in_ : int
        Always 1.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> x = rng.random(1000, dtype=np.float32)
    >>> y = x + 0.1 * rng.standard_normal(1000).astype(np.float32)
    >>> model = mojolearn.IsotonicRegression(out_of_bounds="clip").fit(x, y)
    >>> y_fit = model.predict(x)
    """
    _mojolearn_native_public = True
    # Runs on both devices (its operations call through the estimator's
    # route). Its constructor and setter are the shared full-reset door's,
    # which gives the class `device=` and checks it (lane dw-core).
    _mojolearn_device = True

    _BINDING = _BINDING

    # Runs as a native member of a meta-estimator: (member family, kind) of
    # core/member_families.mojo (MEMBER_FAMILY_XLINEAR = 2) and core/xlinear_member.mojo.
    _mojolearn_member = (2, 14)
    _estimator_type = "regressor"
    # scikit-learn's IsotonicRegression tags: X is one feature, 1-D
    _sklearn_input_tags = {"one_d_array": True, "two_d_array": False}

    def __init__(self, *, y_min=None, y_max=None, increasing=True, out_of_bounds="nan", numeric_mode=None):
        self.y_min, self.y_max, self.increasing, self.out_of_bounds = y_min, y_max, increasing, out_of_bounds
        self.numeric_mode = numeric_mode

    def fit(self, X, y, sample_weight=None):
        """Fit the monotone function.

        Parameters
        ----------
        X : array-like of shape (n_samples,) or (n_samples, 1)
            Training feature, converted to float32.
        y : array-like of shape (n_samples,)
            Targets.
        sample_weight : array-like of shape (n_samples,) or float, optional
            Non-negative weights with a positive sum.

        Returns
        -------
        self : IsotonicRegression
            The fitted model.

        Raises
        ------
        ValueError
            If ``out_of_bounds`` is invalid, ``X`` is empty or not 1-D, or
            the weights are invalid.
        """
        return _XL_CALL(self, "isotonic_fit", (X, y, sample_weight), _XL_CONTEXT)

    def predict(self, T):
        """Predict by linear interpolation; same as ``transform``.

        Parameters
        ----------
        T : array-like of shape (n_samples,) or (n_samples, 1)
            Values to predict at.

        Returns
        -------
        y_pred : float32 array of shape (n_samples,)
            Interpolated fitted values.
        """
        return _XL_CALL(self, "isotonic_predict", (T,), _XL_CONTEXT)

    #: Output name `isotonicregression0`, scikit-learn's (bindings/feature_names_pack.mojo); with it the
    #: class has `set_output`. Its transform returns a 1-D array, which a set_output table call returns
    #: unchanged (bindings/frame_output_pack.mojo wraps 2-D arrays only; scikit-learn's pandas container
    #: would make a one-column table of it).
    get_feature_names_out = names_rule(PREFIXED, "y_thresholds_", AXIS_ONE)

    def transform(self, T):
        """Interpolate the fitted function at ``T``.

        Parameters
        ----------
        T : array-like of shape (n_samples,) or (n_samples, 1)
            Values to transform, converted to float32.

        Returns
        -------
        y_pred : float32 array of shape (n_samples,)
            Interpolated fitted values; values outside the training range
            follow ``out_of_bounds``.

        Raises
        ------
        RuntimeError
            If the model is not fitted.
        ValueError
            With ``out_of_bounds='raise'``, if a value of ``T`` is outside
            the training range.
        """
        return _XL_CALL(self, "isotonic_transform", (T,), _XL_CONTEXT)

    def fit_transform(self, X, y, sample_weight=None):
        """Fit, then return the fitted values at ``X``.

        Parameters
        ----------
        X : array-like of shape (n_samples,) or (n_samples, 1)
            Training feature.
        y : array-like of shape (n_samples,)
            Targets.
        sample_weight : array-like of shape (n_samples,) or float, optional
            Non-negative weights with a positive sum.

        Returns
        -------
        y_fit : float32 array of shape (n_samples,)
            Fitted values.
        """
        return _XL_CALL(self, "isotonic_fit_transform", (X, y, sample_weight), _XL_CONTEXT)

    def score(self, X, y, sample_weight=None):
        """Coefficient of determination R^2 of ``predict(X)`` against ``y``.

        Parameters
        ----------
        X : array-like of shape (n_samples,) or (n_samples, 1)
            Test samples.
        y : array-like of shape (n_samples,)
            True targets.
        sample_weight : array-like of shape (n_samples,), default None
            Sample weights.

        Returns
        -------
        float
            R^2; 1.0 is a perfect fit.
        """
        return _XL_CALL(self, "isotonic_score", (X, y, sample_weight), _XL_CONTEXT)


# glue: once at import. The linear door holds this class's public name and
# runs the family's class connections; imported first, this module imports it,
# and it imports every linear algorithm module (this one included).
from . import _expansion_linear  # noqa: E402,F401
