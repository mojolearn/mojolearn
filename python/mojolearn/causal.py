# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Causal inference and uplift modelling.

Every public method is one native call of the causal family's entry (python/mojolearn/_causal_door.py,
bindings/causal_family_door.mojo), which reads the inputs, runs causal/*.mojo on the host cores and publishes the
results. The nuisance models are Mojolearn's own LogisticRegression, LinearRegression and Ridge fits, called
natively inside that one call (lane nf-causal, 2026-12-01).
"""
from ._causal_door import (
    CALL as _CALL, CONTEXT as _CONTEXT, PROPENSITY_FIT, PROPENSITY_PREDICT, TRIM, OVERLAP, IPW_FIT, INTERVAL,
)

__all__ = [
    "LogisticRegressionPropensityModel", "compute_propensity_score", "trim_propensity", "overlap_diagnostics",
    "OverlapResult", "IPWEstimator",
]

_DEFAULT_CLIP = (1e-3, 1 - 1e-3)


class LogisticRegressionPropensityModel:
    """Propensity model: the probability of treatment given covariates, from a logistic regression.

    Follows causalml's ``LogisticRegressionPropensityModel``: a logistic regression of the treatment indicator on
    the covariates, whose predicted probabilities are clipped to ``clip_bounds``. The regression is Mojolearn's
    :class:`LogisticRegression` (quasi-Newton solver, the penalty scaled so the minimizer is scikit-learn's
    ``LogisticRegression(C=C)``); causalml's default cross-validated regularization is not used, ``C`` is fixed.

    Parameters
    ----------
    C : float, default 1.0
        Inverse regularization strength, > 0.
    penalty : {'l2', None}, default 'l2'
        The regularization term.
    tol : float, default 1e-4
        Convergence tolerance of the solver.
    max_iter : int, default 1000
        Maximum number of solver iterations.
    fit_intercept : bool, default True
        Whether to fit an (unpenalized) intercept.
    clip_bounds : tuple of two floats, default (1e-3, 0.999)
        Predicted probabilities are clipped to ``[lower, upper]``; ``0 < lower <= upper < 1``.
    device : {None, 'cpu'}, default None
        Where the computation runs. The model runs on the CPU; 'gpu' raises ValueError.

    Attributes
    ----------
    coef_ : Array of shape (n_features,), float32
        Coefficients of the logistic regression.
    intercept_ : float
        Its intercept (0 when ``fit_intercept`` is False).
    n_iter_ : int
        Number of solver iterations run.
    n_features_in_ : int
        Number of features seen in ``fit``.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn.causal import LogisticRegressionPropensityModel
    >>> X = np.array([[0.0], [1.0], [2.0], [3.0]], dtype=np.float32)
    >>> p = LogisticRegressionPropensityModel().fit_predict(X, [0, 0, 1, 1])
    """

    def __init__(self, C=1.0, penalty="l2", tol=1e-4, max_iter=1000, fit_intercept=True, clip_bounds=_DEFAULT_CLIP,
                 device=None):
        self.C = C
        self.penalty = penalty
        self.tol = tol
        self.max_iter = max_iter
        self.fit_intercept = fit_intercept
        self.clip_bounds = clip_bounds
        self.device = device

    def fit(self, X, y):
        """Fit the logistic regression of the treatment ``y`` (0 or 1) on ``X``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Covariates, read as float32.
        y : array-like of shape (n_samples,)
            Treatment indicator: 1 for treated, 0 for control. Both must occur.

        Returns
        -------
        self : LogisticRegressionPropensityModel
        """
        return _CALL(PROPENSITY_FIT, (self, X, y, None, False, False), _CONTEXT)

    def predict(self, X):
        """Clipped probability of treatment of each row.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)

        Returns
        -------
        p : Array of shape (n_samples,), float64
        """
        return _CALL(PROPENSITY_PREDICT, (self, X), _CONTEXT)

    def fit_predict(self, X, y):
        """Fit on ``(X, y)`` and return the clipped probability of treatment of each row of ``X``.

        Returns
        -------
        p : Array of shape (n_samples,), float64
        """
        return _CALL(PROPENSITY_FIT, (self, X, y, None, True, False), _CONTEXT)


def compute_propensity_score(X, treatment, p_model=None, X_pred=None, treatment_pred=None, calibrate_p=False,
                             clip_bounds=_DEFAULT_CLIP, device=None):
    """Propensity scores from a logistic regression of the treatment on the covariates.

    Follows causalml's ``compute_propensity_score``. ``calibrate_p`` defaults to False here (causalml's default is
    True, an isotonic calibration of the scores); True raises NotImplementedError.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        Covariates the model is fitted on.
    treatment : array-like of shape (n_samples,)
        Treatment indicator (0 or 1).
    p_model : LogisticRegressionPropensityModel or None, default None
        The model to fit; None uses ``LogisticRegressionPropensityModel(clip_bounds=clip_bounds)``.
    X_pred : array-like of shape (n_pred, n_features) or None, default None
        Rows to score; None scores ``X``.
    treatment_pred : array-like or None, default None
        Treatment of ``X_pred`` rows; read only by the calibration, which is not available.
    calibrate_p : bool, default False
        Must be False.
    clip_bounds : tuple of two floats, default (1e-3, 0.999)
        Bounds of the default model's scores.
    device : {None, 'cpu'}, default None
        Where the default model runs.

    Returns
    -------
    p : Array of shape (n_pred,), float64
        Clipped propensity scores.
    p_model : LogisticRegressionPropensityModel
        The fitted model.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn.causal import compute_propensity_score
    >>> X = np.array([[0.0], [1.0], [2.0], [3.0]], dtype=np.float32)
    >>> p, model = compute_propensity_score(X, [0, 1, 0, 1])
    """
    if p_model is None:
        p_model = LogisticRegressionPropensityModel(clip_bounds=clip_bounds, device=device)
    p = _CALL(PROPENSITY_FIT, (p_model, X, treatment, X_pred, True, calibrate_p), _CONTEXT)
    return p, p_model


def trim_propensity(propensity, *, method="crump", bounds=(0.1, 0.9), device=None):
    """Rows whose propensity score lies inside a trimming band.

    ``method='crump'`` is the rule of Crump, Hotz, Imbens and Mitnik (2009): with ``g = 1 / (e (1 - e))``, no row is
    trimmed when ``max g <= 2 mean g``; otherwise the band is ``[alpha, 1 - alpha]`` with
    ``alpha = 1/2 - sqrt(1/4 - 1/gamma)`` and ``gamma = 2 E[g | g <= gamma]``. ``method='bounds'`` keeps the rows
    with ``bounds[0] <= e <= bounds[1]``. Both band edges are inclusive.

    Parameters
    ----------
    propensity : array-like of shape (n_samples,)
        Propensity scores; strictly between 0 and 1 for ``'crump'``.
    method : {'crump', 'bounds'}, default 'crump'
    bounds : tuple of two floats, default (0.1, 0.9)
        The band of ``method='bounds'``.
    device : {None, 'cpu'}, default None

    Returns
    -------
    keep : Array of shape (n_samples,), uint8
        1 for a kept row, 0 for a trimmed one.
    band : tuple of two floats
        The band applied.

    Examples
    --------
    >>> from mojolearn.causal import trim_propensity
    >>> keep, band = trim_propensity([0.02, 0.4, 0.5, 0.6, 0.97], method="bounds", bounds=(0.1, 0.9))
    """
    return _CALL(TRIM, (propensity, method, bounds, device), _CONTEXT)


class OverlapResult:
    """Overlap diagnostics of a propensity score, returned by :func:`overlap_diagnostics`.

    Arm vectors hold ``[control, treated]``.

    Attributes
    ----------
    propensity_min, propensity_max, propensity_mean : Array of shape (2,), float64
        Extremes and mean of the score in each arm.
    common_support : Array of shape (2,), float64
        ``[max of the minima, min of the maxima]``.
    n_outside_support : int
        Rows whose score lies outside the common support.
    effective_sample_size : Array of shape (2,), float64
        ``(sum w)^2 / sum w^2`` in each arm under the ATE weights ``1/e`` and ``1/(1-e)``.
    smd_unweighted, smd_weighted : Array of shape (n_features,), float64, or None
        Standardized mean difference of each covariate, ``(m1 - m0) / sqrt((v1 + v0) / 2)``, unweighted and under the
        ATE weights; the denominator is the unweighted pooled standard deviation in both. None without ``X``.
    """


def overlap_diagnostics(X, treatment, propensity, *, device=None):
    """Overlap and balance diagnostics of a propensity score.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features) or None
        Covariates for the standardized mean differences; None skips them.
    treatment : array-like of shape (n_samples,)
        Treatment indicator (0 or 1).
    propensity : array-like of shape (n_samples,)
        Propensity scores, strictly between 0 and 1.
    device : {None, 'cpu'}, default None

    Returns
    -------
    result : OverlapResult

    Examples
    --------
    >>> from mojolearn.causal import overlap_diagnostics
    >>> r = overlap_diagnostics(None, [0, 1, 0, 1], [0.2, 0.3, 0.6, 0.7])
    >>> r.n_outside_support
    2
    """
    return _CALL(OVERLAP, (OverlapResult(), X, treatment, propensity, device), _CONTEXT)


class IPWEstimator:
    """Inverse probability weighting estimate of an average treatment effect.

    Fits a propensity model (unless scores are given), clips and optionally trims the scores, and weights the
    outcomes. ``weighting='horvitz_thompson'`` divides the weighted sums by the number of rows;
    ``'hajek'`` normalizes the weights within each arm; ``'stabilized'`` reports the stabilized weights and gives the
    normalized estimate. The ATT weights are 1 for treated rows and ``e / (1 - e)`` for controls. The standard error is
    the influence-function sandwich with the propensity treated as known.

    Parameters
    ----------
    estimand : {'ate', 'att'}, default 'ate'
    weighting : {'hajek', 'horvitz_thompson', 'stabilized'}, default 'hajek'
    propensity_model : LogisticRegression, LogisticRegressionPropensityModel or None, default None
        Mojolearn model whose parameters fit the propensity; None is ``LogisticRegression()``.
    clip_bounds : tuple of two floats, default (1e-3, 0.999)
        Bounds the propensity scores are clipped to.
    trim : None, 'crump' or tuple of two floats, default None
        Trimming rule applied after clipping (see :func:`trim_propensity`).
    alpha : float, default 0.05
        The confidence interval has level ``1 - alpha``.
    device : {None, 'cpu'}, default None

    Attributes
    ----------
    effect_ : float
        Estimated ATE or ATT.
    stderr_ : float
        Its standard error.
    conf_int_ : tuple of two floats
        Normal confidence interval at level ``1 - alpha``.
    pvalue_ : float
        Two-sided p-value of zero effect.
    mu1_, mu0_ : float
        Weighted outcome means of the treated and control arms.
    propensity_ : Array of shape (n_samples,), float64
        Clipped propensity scores used.
    weights_ : Array of shape (n_samples,), float64
        Weight of each row (0 for trimmed rows).
    kept_ : Array of shape (n_samples,), uint8
        1 for rows kept by the trimming rule.
    n_kept_ : int
    trim_bounds_ : tuple of two floats
        The trimming band applied ((0, 1) without trimming).
    n_iter_ : int
        Solver iterations of the propensity fit (0 when scores were given).

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn.causal import IPWEstimator
    >>> rng = np.random.default_rng(0)
    >>> X = rng.normal(size=(200, 3)).astype(np.float32)
    >>> t = (X[:, 0] > 0).astype(np.int64)
    >>> y = X[:, 1] + 2.0 * t
    >>> est = IPWEstimator().fit(X, t, y)
    """

    def __init__(self, estimand="ate", weighting="hajek", propensity_model=None, clip_bounds=_DEFAULT_CLIP, trim=None,
                 alpha=0.05, device=None):
        self.estimand = estimand
        self.weighting = weighting
        self.propensity_model = propensity_model
        self.clip_bounds = clip_bounds
        self.trim = trim
        self.alpha = alpha
        self.device = device

    def fit(self, X, treatment, y, p=None):
        """Estimate the effect.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features) or None
            Covariates of the propensity model; may be None when ``p`` is given.
        treatment : array-like of shape (n_samples,)
            Treatment indicator (0 or 1).
        y : array-like of shape (n_samples,)
            Outcome.
        p : array-like of shape (n_samples,) or None, default None
            Propensity scores to use instead of fitting a model (clipped to ``clip_bounds``).

        Returns
        -------
        self : IPWEstimator
        """
        return _CALL(IPW_FIT, (self, X, treatment, y, p), _CONTEXT)

    def estimate_ate(self, X, treatment, y, p=None):
        """Fit and return ``(effect, lower, upper)``, as causalml's ``estimate_ate``."""
        _CALL(IPW_FIT, (self, X, treatment, y, p), _CONTEXT)
        return self.effect_, self.conf_int_[0], self.conf_int_[1]

    def conf_int(self, alpha=0.05):
        """Normal confidence interval of the fitted effect at level ``1 - alpha``.

        Returns
        -------
        interval : tuple of two floats
        """
        return _CALL(INTERVAL, (self.effect_, self.stderr_, alpha), _CONTEXT)
