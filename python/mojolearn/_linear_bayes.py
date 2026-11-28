# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""BayesianRidge and ARDRegression (x_linear/bayes.mojo).

Their public names are held by `_expansion_linear.py`, which imports this
module; `_linear_common.py` holds the mixins and the native owner.
"""
# glue: once at import: the classes keep `mojolearn._expansion_linear` as their
# module (`_linear_common`).
globals()["__name__"] = __package__ + "._expansion_linear"
from ._mode import NumericModeMixin
from ._linear_common import _BINDING, _LinearRegressorMixin, _XL_CALL, _XL_CONTEXT

# ---------------------------------------------------------- Bayesian / ARD
# Reference: scikit-learn sklearn/linear_model/_bayes.py; kernel
# x_linear/bayes.mojo (Jacobi eigenpairs of the centered Gram; Cholesky sigma).


class BayesianRidge(_LinearRegressorMixin, NumericModeMixin):
    """Bayesian ridge regression.

    Follows scikit-learn's BayesianRidge: estimates the noise precision
    ``alpha_`` and the weight precision ``lambda_`` by maximizing the
    marginal likelihood (evidence). ``compute_score=True`` raises
    ValueError.

    Parameters
    ----------
    max_iter : int, default 300
        Maximum number of iterations.
    tol : float, default 1e-3
        Stop when the weights change by less than this.
    alpha_1, alpha_2 : float, default 1e-6
        Shape and rate of the Gamma prior over ``alpha``.
    lambda_1, lambda_2 : float, default 1e-6
        Shape and rate of the Gamma prior over ``lambda``.
    alpha_init : float or None, default None
        Starting value of ``alpha``; None starts from the inverse variance of ``y``.
    lambda_init : float or None, default None
        Starting value of ``lambda``; None starts from 1.
    compute_score : bool, default False
        Not supported: True raises ValueError.
    fit_intercept : bool, default True
        Whether to fit an intercept.
    copy_X : bool, default True
        Accepted for compatibility; ``X`` is never modified.
    verbose : bool, default False
        Accepted for compatibility; ignored.
    numeric_mode : str or None, default None
        Numeric mode for this model (``'identical'``
        or ``'fast'``); None uses the process
        default (see :func:`mojolearn.set_numeric_mode`).

    Attributes
    ----------
    coef_ : float32 array of shape (n_features,)
        Posterior mean of the weights.
    intercept_ : float
        Intercept.
    alpha_ : float
        Estimated noise precision.
    lambda_ : float
        Estimated weight precision.
    sigma_ : float32 array of shape (n_features, n_features)
        Posterior covariance of the weights.
    X_offset_ : float32 array of shape (n_features,)
        Feature means subtracted before the fit (zeros without an intercept).
    X_scale_ : float32 array of shape (n_features,)
        Feature scales (ones).
    n_iter_ : int
        Number of iterations run.
    n_features_in_ : int
        Number of features seen in ``fit``.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> X = rng.random((1000, 8), dtype=np.float32)
    >>> y = X @ np.arange(8, dtype=np.float32)
    >>> model = mojolearn.BayesianRidge().fit(X, y)
    """

    _BINDING = _BINDING

    # Runs as a native member of a meta-estimator: (member family, kind) of
    # core/member_families.mojo (MEMBER_FAMILY_XLINEAR = 2) and core/xlinear_member.mojo.
    _mojolearn_member = (2, 4)

    def __init__(self, *, max_iter=300, tol=1e-3, alpha_1=1e-6, alpha_2=1e-6, lambda_1=1e-6,
                 lambda_2=1e-6, alpha_init=None, lambda_init=None, compute_score=False,
                 fit_intercept=True, copy_X=True, verbose=False, numeric_mode=None, device=None):
        self.max_iter, self.tol, self.alpha_1, self.alpha_2 = max_iter, tol, alpha_1, alpha_2
        self.lambda_1, self.lambda_2, self.alpha_init, self.lambda_init = lambda_1, lambda_2, alpha_init, lambda_init
        self.compute_score, self.fit_intercept, self.copy_X, self.verbose = compute_score, fit_intercept, copy_X, verbose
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
        self : BayesianRidge
            The fitted model.

        Raises
        ------
        ValueError
            If ``compute_score`` is True or the weights are invalid.
        """
        return _XL_CALL(self, "fit_bayes", (X, y, sample_weight), _XL_CONTEXT)

    def predict(self, X, return_std=False):
        """Predict targets with the posterior mean of the weights.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples, converted to float32.
        return_std : bool, default False
            Also return the standard deviation of the posterior predictive
            distribution.

        Returns
        -------
        y_pred : float32 array of shape (n_samples,)
            Predicted values (the predictive mean).
        y_std : float32 array of shape (n_samples,)
            Predictive standard deviation; returned only when
            ``return_std`` is True.
        """
        return _XL_CALL(self, "regressor_predict", (X, return_std), _XL_CONTEXT)

    @property
    def sigma_(self):
        """Posterior covariance of the weights, float32 of shape (n_features, n_features)."""
        return _XL_CALL(self, "bayes_sigma", (), _XL_CONTEXT)


class ARDRegression(_LinearRegressorMixin, NumericModeMixin):
    """Bayesian ARD (automatic relevance determination) regression.

    Follows scikit-learn's ARDRegression: one precision per weight,
    estimated by evidence maximization; features whose precision exceeds
    ``threshold_lambda`` are pruned (their weight is 0). Needs at least 2
    samples. ``compute_score=True`` raises ValueError; ``fit`` takes no
    ``sample_weight``.

    Parameters
    ----------
    max_iter : int, default 300
        Maximum number of iterations.
    tol : float, default 1e-3
        Stop when the weights change by less than this.
    alpha_1, alpha_2 : float, default 1e-6
        Shape and rate of the Gamma prior over ``alpha``.
    lambda_1, lambda_2 : float, default 1e-6
        Shape and rate of the Gamma prior over each ``lambda``.
    compute_score : bool, default False
        Not supported: True raises ValueError.
    threshold_lambda : float, default 1e4
        Precision above which a weight is pruned.
    fit_intercept : bool, default True
        Whether to fit an intercept.
    copy_X : bool, default True
        Accepted for compatibility; ``X`` is never modified.
    verbose : bool, default False
        Accepted for compatibility; ignored.
    numeric_mode : str or None, default None
        Numeric mode for this model (``'identical'``
        or ``'fast'``); None uses the process
        default (see :func:`mojolearn.set_numeric_mode`).

    Attributes
    ----------
    coef_ : float32 array of shape (n_features,)
        Posterior mean of the weights.
    intercept_ : float
        Intercept.
    alpha_ : float
        Estimated noise precision.
    lambda_ : float32 array of shape (n_features,)
        Estimated precision of each weight.
    sigma_ : float32 array of shape (n_kept, n_kept)
        Posterior covariance of the weights of the kept features (those with
        ``lambda_ < threshold_lambda``).
    X_offset_ : float32 array of shape (n_features,)
        Feature means subtracted before the fit (zeros without an intercept).
    X_scale_ : float32 array of shape (n_features,)
        Feature scales (ones).
    n_iter_ : int
        Number of iterations run.
    n_features_in_ : int
        Number of features seen in ``fit``.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> X = rng.random((1000, 8), dtype=np.float32)
    >>> y = 3 * X[:, 0] - 2 * X[:, 1]
    >>> model = mojolearn.ARDRegression().fit(X, y)
    """

    _BINDING = _BINDING

    # Runs as a native member of a meta-estimator: (member family, kind) of
    # core/member_families.mojo (MEMBER_FAMILY_XLINEAR = 2) and core/xlinear_member.mojo.
    _mojolearn_member = (2, 5)

    def __init__(self, *, max_iter=300, tol=1e-3, alpha_1=1e-6, alpha_2=1e-6, lambda_1=1e-6,
                 lambda_2=1e-6, compute_score=False, threshold_lambda=1e4, fit_intercept=True,
                 copy_X=True, verbose=False, numeric_mode=None, device=None):
        self.max_iter, self.tol, self.alpha_1, self.alpha_2 = max_iter, tol, alpha_1, alpha_2
        self.lambda_1, self.lambda_2, self.compute_score = lambda_1, lambda_2, compute_score
        self.threshold_lambda, self.fit_intercept, self.copy_X, self.verbose = (
            threshold_lambda, fit_intercept, copy_X, verbose)
        self.numeric_mode = numeric_mode
        self.device = device

    def fit(self, X, y):
        """Fit the model.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data, converted to float32; values must be finite.
        y : array-like of shape (n_samples,)
            Targets.

        Returns
        -------
        self : ARDRegression
            The fitted model.

        Raises
        ------
        ValueError
            If ``compute_score`` is True or there are fewer than 2 samples.
        """
        return _XL_CALL(self, "fit_ard", (X, y), _XL_CONTEXT)

    # BayesianRidge's posterior-mean predict, the same one native call.
    predict = BayesianRidge.predict


# glue: once at import. The linear door holds these classes' public names and
# runs the family's class connections; imported first, this module imports it,
# and it imports every linear algorithm module (this one included).
import importlib as _importlib  # noqa: E402
_importlib.import_module(__package__ + "._expansion_linear")
