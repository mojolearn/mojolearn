# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""HuberRegressor (x_linear/huber.mojo).

Its public name is held by `_expansion_linear.py`, which imports this module;
`_linear_common.py` holds the mixins and the native owner.
"""
# glue: once at import: the class keeps `mojolearn._expansion_linear` as its
# module (`_linear_common`).
globals()["__name__"] = __package__ + "._expansion_linear"
from ._mode import NumericModeMixin
from ._linear_common import _BINDING, _LinearRegressorMixin, _XL_CALL, _XL_CONTEXT

# -------------------------------------------------------------------- Huber
# Reference: scikit-learn sklearn/linear_model/_huber.py; kernel
# x_linear/huber.mojo (L-BFGS, x_linear/lbfgs.mojo, sigma = exp(s)).


class HuberRegressor(_LinearRegressorMixin, NumericModeMixin):
    """Linear regression with the Huber loss, robust to outliers.

    Follows scikit-learn's HuberRegressor: an L2-regularized linear model
    whose scale is estimated jointly with the weights, solved by L-BFGS.

    Parameters
    ----------
    epsilon : float, default 1.35
        Residuals larger than ``epsilon * scale_`` count as outliers; must be >= 1.0.
    max_iter : int, default 100
        Maximum number of L-BFGS iterations.
    alpha : float, default 0.0001
        L2 regularization strength.
    warm_start : bool, default False
        Not supported: True raises ValueError.
    fit_intercept : bool, default True
        Whether to fit an intercept.
    tol : float, default 1e-05
        Stopping tolerance.
    numeric_mode : str or None, default None
        Numeric mode for this model (``'identical'``
        or ``'fast'``); None uses the process
        default (see :func:`mojolearn.set_numeric_mode`).

    Attributes
    ----------
    coef_ : float32 array of shape (n_features,)
        Weights.
    intercept_ : float
        Intercept.
    scale_ : float
        Estimated scale of the residuals.
    n_iter_ : int
        Number of iterations run.
    outliers_ : list of bool
        For each training row, whether its absolute residual exceeds
        ``epsilon * scale_``.
    n_features_in_ : int
        Number of features seen in ``fit``.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> X = rng.random((1000, 8), dtype=np.float32)
    >>> y = X @ np.arange(8, dtype=np.float32)
    >>> model = mojolearn.HuberRegressor().fit(X, y)
    """

    _BINDING = _BINDING

    # Runs as a native member of a meta-estimator: (member family, kind) of
    # core/member_families.mojo (MEMBER_FAMILY_XLINEAR = 2) and core/xlinear_member.mojo.
    _mojolearn_member = (2, 3)

    def __init__(self, *, epsilon=1.35, max_iter=100, alpha=0.0001, warm_start=False,
                 fit_intercept=True, tol=1e-05, numeric_mode=None, device=None):
        self.epsilon, self.max_iter, self.alpha = epsilon, max_iter, alpha
        self.warm_start, self.fit_intercept, self.tol = warm_start, fit_intercept, tol
        self.numeric_mode = numeric_mode
        self.device = device

    def fit(self, X, y, sample_weight=None):
        """Fit the model.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data, converted to float32; values must be finite.
        y : array-like of shape (n_samples,)
            Targets.
        sample_weight : array-like of shape (n_samples,) or float, optional
            Non-negative weights with a positive sum.

        Returns
        -------
        self : HuberRegressor
            The fitted model.

        Raises
        ------
        ValueError
            If ``epsilon < 1``, ``warm_start`` is True or the weights are invalid.
        """
        return _XL_CALL(self, "fit_huber", (X, y, sample_weight), _XL_CONTEXT)


# glue: once at import. The linear door holds this class's public name and
# runs the family's class connections; imported first, this module imports it,
# and it imports every linear algorithm module (this one included).
import importlib as _importlib  # noqa: E402
_importlib.import_module(__package__ + "._expansion_linear")
