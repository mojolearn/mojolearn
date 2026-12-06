# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Causal inference and uplift modelling.

Every public method is one native call of the causal family's entry (bindings/mojolearn/_causal_door.py,
bindings/causal_family_door.mojo), which reads the inputs, runs causal/*.mojo on the host cores or the GPU and publishes the
results. The nuisance models are Mojolearn's own LogisticRegression, LinearRegression and Ridge fits, called
natively inside that one call (lane nf-causal, 2026-12-01).
"""
from ._causal_door import (
    CALL as _CALL, CONTEXT as _CONTEXT, PROPENSITY_FIT, PROPENSITY_PREDICT, TRIM, OVERLAP, IPW_FIT, INTERVAL,
    DR_FIT, DR_EFFECT, MATCH, META_FIT, META_EFFECT, UPLIFT_CURVE, UPLIFT_SCORE, VENDOR_USED,
)
from ._mode import CheckMixin as _CheckMixin, ParamsMixin as _ParamsMixin, SklearnTagsMixin as _SklearnTagsMixin
from . import _digest_fields

# DIGESTS (lane cov-nf-c, 2026-12-01). Every fitted causal object and the overlap result take `digest_` and
# `training_digest_` from the shared base (`_mode.CheckMixin`): one native call that hashes, in Mojo, the public
# fitted attributes (names ending in "_") plus the fields entered below, so a user fits on two devices with their own
# data and compares two strings. Rows entered once, at this module's import, before the classes; nothing runs at fit.
# - LogisticRegressionPropensityModel.predict reads `fit_intercept` and `clip_bounds` (bindings/causal_ipw_door.mojo
#   causal_propensity_predict): constructor parameters that decide the answers, hashed by name and value.
# - OverlapResult holds its results under public names without the trailing "_" (causalml's), so they are named here;
#   the door marks the result fitted (`_mojolearn_fitted`) when it fills it.
# `n_iter_` (IPWEstimator, the propensity model) is a training record: in `training_digest_`, not in `digest_`.
_digest_fields.rows(
    EXTRA_BY_NAME={
        "OverlapResult": ("propensity_min", "propensity_max", "propensity_mean", "common_support",
                          "n_outside_support", "effective_sample_size", "smd_unweighted", "smd_weighted"),
    },
    PARAMS_BY_NAME={
        "LogisticRegressionPropensityModel": ("fit_intercept", "clip_bounds"),
    },
)

__all__ = [
    "LogisticRegressionPropensityModel", "compute_propensity_score", "trim_propensity", "overlap_diagnostics",
    "OverlapResult", "IPWEstimator", "DRLearner", "NearestNeighborMatch", "SLearner", "TLearner", "XLearner",
    "uplift_curve", "qini_curve", "perfect_uplift_curve", "perfect_qini_curve", "uplift_auc_score",
    "qini_auc_score",
]

# the learner kinds of bindings/causal_uplift_door.mojo (causal/meta.mojo META_S, META_T, META_X)
_META_S = 0
_META_T = 1
_META_X = 2
# the curve and score kinds of bindings/causal_uplift_door.mojo
_CURVE_UPLIFT = 0
_CURVE_QINI = 1
_CURVE_PERFECT_UPLIFT = 2
_CURVE_PERFECT_QINI = 3
_SCORE_UPLIFT = 0
_SCORE_QINI = 1

_DEFAULT_CLIP = (1e-3, 0.999)


class LogisticRegressionPropensityModel(_CheckMixin):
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
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs: None on this installation's device, 'gpu' on the GPU (it requires a GPU
        installation), 'cpu' on the CPU. Every device returns the same bits.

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

    # `device=` runs this class on the GPU or the CPU from one fitted state held in the instance dictionary, so
    # `check` hands that state to its other-device twin (bindings/mojolearn/_check_both.py `on_device`; lane
    # fault-verify, 2026-12-02: without it `check` looked for a save and compared nothing)
    _mojolearn_device = True

    # scikit-learn's estimator surface (lane tfix-c, 2026-12-05, Andrew: every public class with fit has it): the
    # constructor-signature `get_params` / `set_params` of _mode.ParamsMixin (its native parameter schema, connected
    # when this module loads; `set_params` rebuilds through the constructor and drops a fit, as every package
    # estimator's does) and the tag methods of _mode.SklearnTagsMixin, taken as the digest properties are taken from
    # CheckMixin. Nothing per call.
    _get_param_names = vars(_ParamsMixin)["_get_param_names"]
    get_params = vars(_ParamsMixin)["get_params"]
    set_params = vars(_ParamsMixin)["set_params"]
    __sklearn_tags__ = vars(_SklearnTagsMixin)["__sklearn_tags__"]
    __sklearn_is_fitted__ = vars(_SklearnTagsMixin)["__sklearn_is_fitted__"]

    def __init__(self, C=1.0, penalty="l2", tol=1e-4, max_iter=1000, fit_intercept=True, clip_bounds=_DEFAULT_CLIP,
                 device=None):
        self.C = C
        self.penalty = penalty
        self.tol = tol
        self.max_iter = max_iter
        self.fit_intercept = fit_intercept
        self.clip_bounds = clip_bounds
        self.device = device

    def vendor_used(self):
        """The backend this estimator runs on.

        Returns
        -------
        str
            ``'cpu'`` for a ``device="cpu"`` estimator or a CPU-only installation, otherwise this installation's
            vendor (``'metal'``, ``'cuda'`` or ``'hip'``), read from the compiled binary the estimator's calls use.
        """
        return _CALL(VENDOR_USED, (self,), _CONTEXT)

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
    device : {None, 'gpu', 'cpu'}, default None
        Where the model is fitted and scored: None on this installation's device, 'gpu' on the GPU, 'cpu' on the
        CPU. Every device returns the same bits.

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
    return _CALL(PROPENSITY_FIT, (p_model, X, treatment, X_pred, True, calibrate_p,
                                  (LogisticRegressionPropensityModel, clip_bounds, device)), _CONTEXT)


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
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs: None on this installation's device, 'gpu' on the GPU (it requires a GPU
        installation), 'cpu' on the CPU. Every device returns the same bits.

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


class OverlapResult(_CheckMixin):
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
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs: None on this installation's device, 'gpu' on the GPU (it requires a GPU
        installation), 'cpu' on the CPU. Every device returns the same bits.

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


class IPWEstimator(_CheckMixin):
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
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs: None on this installation's device, 'gpu' on the GPU (it requires a GPU
        installation), 'cpu' on the CPU. Every device returns the same bits.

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

    # `device=` runs this class on the GPU or the CPU from one fitted state held in the instance dictionary, so
    # `check` hands that state to its other-device twin (bindings/mojolearn/_check_both.py `on_device`; lane
    # fault-verify, 2026-12-02: without it `check` looked for a save and compared nothing)
    _mojolearn_device = True
    # `check` with fit=(X, treatment, y[, p]) runs the fit on each device and compares what each device computed:
    # the propensity scores, weights, kept rows and the effect with its error and arm means
    # (bindings/mojolearn/_check_both.py `_mojolearn_check_fit`; lane fault-verify-2, 2026-12-02: before, `check` read
    # conf_int, host interval arithmetic on two fitted scalars)
    _mojolearn_check_fit = ("fit", ("propensity_", "weights_", "kept_", "n_kept_", "effect_", "stderr_", "mu1_",
                                    "mu0_", "n_iter_"))

    # scikit-learn's estimator surface (lane tfix-c, 2026-12-05, Andrew: every public class with fit has it): the
    # constructor-signature `get_params` / `set_params` of _mode.ParamsMixin (its native parameter schema, connected
    # when this module loads; `set_params` rebuilds through the constructor and drops a fit, as every package
    # estimator's does) and the tag methods of _mode.SklearnTagsMixin, taken as the digest properties are taken from
    # CheckMixin. Nothing per call.
    _get_param_names = vars(_ParamsMixin)["_get_param_names"]
    get_params = vars(_ParamsMixin)["get_params"]
    set_params = vars(_ParamsMixin)["set_params"]
    __sklearn_tags__ = vars(_SklearnTagsMixin)["__sklearn_tags__"]
    __sklearn_is_fitted__ = vars(_SklearnTagsMixin)["__sklearn_is_fitted__"]

    def __init__(self, estimand="ate", weighting="hajek", propensity_model=None, clip_bounds=_DEFAULT_CLIP, trim=None,
                 alpha=0.05, device=None):
        self.estimand = estimand
        self.weighting = weighting
        self.propensity_model = propensity_model
        self.clip_bounds = clip_bounds
        self.trim = trim
        self.alpha = alpha
        self.device = device

    def vendor_used(self):
        """The backend this estimator runs on.

        Returns
        -------
        str
            ``'cpu'`` for a ``device="cpu"`` estimator or a CPU-only installation, otherwise this installation's
            vendor (``'metal'``, ``'cuda'`` or ``'hip'``), read from the compiled binary the estimator's calls use.
        """
        return _CALL(VENDOR_USED, (self,), _CONTEXT)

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
        return _CALL(IPW_FIT, (self, X, treatment, y, p, False), _CONTEXT)

    def estimate_ate(self, X, treatment, y, p=None):
        """Fit and return ``(effect, lower, upper)``, as causalml's ``estimate_ate``."""
        return _CALL(IPW_FIT, (self, X, treatment, y, p, True), _CONTEXT)

    def conf_int(self, alpha=0.05):
        """Normal confidence interval of the fitted effect at level ``1 - alpha``.

        Returns
        -------
        interval : tuple of two floats
        """
        return _CALL(INTERVAL, (self.effect_, self.stderr_, alpha), _CONTEXT)


class DRLearner(_CheckMixin):
    """Doubly robust (augmented inverse probability weighting) learner with cross-fitting.

    Follows econml's ``DRLearner`` for a binary treatment. The rows are split into ``cv`` folds stratified by
    treatment; for each fold a propensity model and one outcome model per arm are fitted on the other folds and
    predict the fold's rows. With the out-of-fold nuisances ``e``, ``mu0`` and ``mu1`` the pseudo-outcome is
    ``mu1 - mu0 + T (Y - mu1) / e - (1 - T) (Y - mu0) / (1 - e)``; its mean is the ATE, with standard error
    ``sd / sqrt(n)``. With ``X``, the CATE model is the least-squares regression of the pseudo-outcome on ``X``
    (econml's ``LinearDRLearner`` final stage). econml fits one outcome model on ``(X, W, T)``; here each arm has its
    own outcome model, the usual AIPW construction.

    Parameters
    ----------
    model_propensity : 'auto', LogisticRegression, LogisticRegressionPropensityModel or None, default 'auto'
        Mojolearn model whose parameters fit the propensity; 'auto' and None are ``LogisticRegression()``.
    model_regression : 'auto', LinearRegression, Ridge or None, default 'auto'
        Mojolearn model whose parameters fit each arm's outcome; 'auto' and None are ``LinearRegression()``.
    model_final : None, default None
        The final model is the least-squares regression; any other value raises NotImplementedError.
    featurizer : None, default None
        Must be None.
    min_propensity : float, default 1e-6
        Propensities are clipped to ``[min_propensity, 1 - min_propensity]``.
    categories : 'auto', default 'auto'
        The treatment is 0 or 1.
    cv : int, default 2
        Number of cross-fitting folds.
    mc_iters : None, default None
        Must be None (one cross-fitting split).
    random_state : int or None, default None
        Seed of the fold assignment; None uses 0, so a fit is reproducible.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs: None on this installation's device, 'gpu' on the GPU (it requires a GPU
        installation), 'cpu' on the CPU. Every device returns the same bits.

    Attributes
    ----------
    ate_, ate_stderr_, ate_pvalue_ : float
        The cross-fitted AIPW average treatment effect, its standard error and two-sided p-value.
    att_, att_stderr_, att_pvalue_ : float
        The doubly robust average treatment effect on the treated, its standard error and p-value.
    propensity_, mu0_, mu1_ : Array of shape (n_samples,), float64
        Out-of-fold nuisance predictions (propensities clipped).
    pseudo_outcome_ : Array of shape (n_samples,), float64
    folds_ : Array of shape (n_samples,), int64
        Fold of each row.
    coef_ : Array of shape (n_features,), float32, or None
        Coefficients of the final CATE model (None when fitted without ``X``).
    intercept_ : float
        Intercept of the final model (the ATE when fitted without ``X``).
    n_features_in_ : int

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn.causal import DRLearner
    >>> rng = np.random.default_rng(0)
    >>> X = rng.normal(size=(400, 3)).astype(np.float32)
    >>> T = (rng.random(400) < 0.5).astype(np.int64)
    >>> Y = X[:, 0] + (1.0 + X[:, 1]) * T
    >>> est = DRLearner(random_state=0).fit(Y, T, X=X)
    >>> cate = est.effect(X[:5])
    """

    # `device=` runs this class on the GPU or the CPU from one fitted state held in the instance dictionary, so
    # `check` hands that state to its other-device twin (bindings/mojolearn/_check_both.py `on_device`; lane
    # fault-verify, 2026-12-02: without it `check` looked for a save and compared nothing)
    _mojolearn_device = True

    # scikit-learn's estimator surface (lane tfix-c, 2026-12-05, Andrew: every public class with fit has it): the
    # constructor-signature `get_params` / `set_params` of _mode.ParamsMixin (its native parameter schema, connected
    # when this module loads; `set_params` rebuilds through the constructor and drops a fit, as every package
    # estimator's does) and the tag methods of _mode.SklearnTagsMixin, taken as the digest properties are taken from
    # CheckMixin. Nothing per call.
    _get_param_names = vars(_ParamsMixin)["_get_param_names"]
    get_params = vars(_ParamsMixin)["get_params"]
    set_params = vars(_ParamsMixin)["set_params"]
    __sklearn_tags__ = vars(_SklearnTagsMixin)["__sklearn_tags__"]
    __sklearn_is_fitted__ = vars(_SklearnTagsMixin)["__sklearn_is_fitted__"]

    def __init__(self, *, model_propensity="auto", model_regression="auto", model_final=None, featurizer=None,
                 min_propensity=1e-6, categories="auto", cv=2, mc_iters=None, random_state=None, device=None):
        self.model_propensity = model_propensity
        self.model_regression = model_regression
        self.model_final = model_final
        self.featurizer = featurizer
        self.min_propensity = min_propensity
        self.categories = categories
        self.cv = cv
        self.mc_iters = mc_iters
        self.random_state = random_state
        self.device = device

    def vendor_used(self):
        """The backend this estimator runs on.

        Returns
        -------
        str
            ``'cpu'`` for a ``device="cpu"`` estimator or a CPU-only installation, otherwise this installation's
            vendor (``'metal'``, ``'cuda'`` or ``'hip'``), read from the compiled binary the estimator's calls use.
        """
        return _CALL(VENDOR_USED, (self,), _CONTEXT)

    def fit(self, Y, T, *, X=None, W=None, sample_weight=None, groups=None, inference=None):
        """Fit the nuisance models by cross-fitting, then the effect.

        Parameters
        ----------
        Y : array-like of shape (n_samples,)
            Outcome.
        T : array-like of shape (n_samples,)
            Treatment indicator (0 or 1).
        X : array-like of shape (n_samples, n_features) or None
            Covariates of the nuisance models and of the CATE model.
        W : array-like of shape (n_samples, n_controls) or None
            Further controls, used by the nuisance models only. ``X`` or ``W`` is required.
        sample_weight, groups : None
            Must be None.
        inference : None or 'auto', default None
            The normal-theory inference of the ATE and the ATT is always computed.

        Returns
        -------
        self : DRLearner
        """
        return _CALL(DR_FIT, (self, Y, T, X, W, sample_weight, groups, inference), _CONTEXT)

    def effect(self, X=None, *, T0=0, T1=1):
        """Conditional average treatment effect of each row of ``X``.

        Returns
        -------
        effect : Array of shape (n_rows,), float64
            The final model's prediction; without ``X`` (a learner fitted without ``X``) the one ATE.
        """
        return _CALL(DR_EFFECT, (self, X, False, T0, T1), _CONTEXT)

    def ate(self, X=None, *, T0=0, T1=1):
        """Average treatment effect: the mean of ``effect(X)``, or the cross-fitted AIPW estimate without ``X``.

        Returns
        -------
        ate : float
        """
        return _CALL(DR_EFFECT, (self, X, True, T0, T1), _CONTEXT)

    def ate_interval(self, X=None, *, T0=0, T1=1, alpha=0.05):
        """Normal confidence interval of the cross-fitted AIPW ATE at level ``1 - alpha``.

        Returns
        -------
        interval : tuple of two floats
        """
        return _CALL(INTERVAL, (self.ate_, self.ate_stderr_, alpha), _CONTEXT)

    def att_interval(self, *, alpha=0.05):
        """Normal confidence interval of the ATT at level ``1 - alpha``.

        Returns
        -------
        interval : tuple of two floats
        """
        return _CALL(INTERVAL, (self.att_, self.att_stderr_, alpha), _CONTEXT)


class NearestNeighborMatch(_CheckMixin):
    """Nearest-neighbour matching of treated rows to control rows on a score (usually the propensity score).

    Follows causalml's ``NearestNeighborMatch`` on one score column. The caliper is in standard deviations of the
    score: a control is eligible when ``|score_t - score_c| <= caliper * std(score)`` (bound inclusive). Each treated
    row takes its ``ratio`` eligible controls with the smallest distance; equal distances go to the control with the
    smaller row index. Without replacement a taken control leaves the pool, and the matching runs in rounds: each
    treated row that still needs a control proposes its nearest free one, a control proposed by several rows goes to
    the nearest of them (equal distances to the row earlier in the visiting order, shuffled when ``shuffle``), and
    the others propose again in the next round. Each row's controls are listed in the order it received them.

    Parameters
    ----------
    caliper : float or None, default 0.2
        Maximum distance in standard deviations of the score; None is no caliper.
    replace : bool, default False
        Whether a control may be matched to several treated rows.
    ratio : int, default 1
        Controls per treated row.
    shuffle : bool, default True
        Order the treated rows by a shuffle (it decides ties between rows without replacement).
    random_state : int or None, default None
        Seed of the shuffled order; None uses 0, so a match is reproducible.
    n_jobs : int, default -1
        The host's cores are always used; any other value raises ValueError.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs: None on this installation's device, 'gpu' on the GPU (it requires a GPU
        installation), 'cpu' on the CPU. Every device returns the same bits.

    Attributes
    ----------
    treated_index_, control_index_ : Array of shape (n_pairs,), int64
        Row indices of each matched pair (a treated row repeats once per matched control).
    n_matched_ : int
        Treated rows with at least one match.
    caliper_ : float
        The absolute caliper applied (``inf`` without a caliper).
    att_, att_stderr_, att_pvalue_ : float
        With an outcome: the mean over matched treated rows of ``y_t - mean(y of its controls)``, its standard error
        ``sd / sqrt(n_matched)`` and two-sided p-value.

    Examples
    --------
    >>> from mojolearn.causal import NearestNeighborMatch
    >>> m = NearestNeighborMatch(caliper=None, replace=True, shuffle=False)
    >>> treated, control = m.match([0.25, 0.5, 0.75, 0.625], [0, 1, 0, 1])
    """

    # `device=` runs this class on the GPU or the CPU from one fitted state held in the instance dictionary, so
    # `check` hands that state to its other-device twin (bindings/mojolearn/_check_both.py `on_device`; lane
    # fault-verify, 2026-12-02: without it `check` looked for a save and compared nothing)
    _mojolearn_device = True
    # `check` with fit=(y, score, treatment) runs `estimate_att` on each device and compares what each device
    # computed: the matched pairs (the distances are |score_t - score_c| of these pairs), the matched count, the
    # absolute caliper and the ATT with its error (bindings/mojolearn/_check_both.py `_mojolearn_check_fit`; lane
    # fault-verify-2, 2026-12-02: before, `check` read att_interval, host interval arithmetic on two fitted scalars)
    _mojolearn_check_fit = ("estimate_att", ("treated_index_", "control_index_", "n_matched_", "caliper_", "att_",
                                             "att_stderr_"))

    def __init__(self, caliper=0.2, replace=False, ratio=1, shuffle=True, random_state=None, n_jobs=-1, device=None):
        self.caliper = caliper
        self.replace = replace
        self.ratio = ratio
        self.shuffle = shuffle
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.device = device

    def vendor_used(self):
        """The backend this estimator runs on.

        Returns
        -------
        str
            ``'cpu'`` for a ``device="cpu"`` estimator or a CPU-only installation, otherwise this installation's
            vendor (``'metal'``, ``'cuda'`` or ``'hip'``), read from the compiled binary the estimator's calls use.
        """
        return _CALL(VENDOR_USED, (self,), _CONTEXT)

    def match(self, score, treatment):
        """Match each treated row to control rows.

        Parameters
        ----------
        score : array-like of shape (n_samples,)
            The matching score of every row.
        treatment : array-like of shape (n_samples,)
            Treatment indicator (0 or 1).

        Returns
        -------
        treated_index, control_index : Array of shape (n_pairs,), int64
        """
        return _CALL(MATCH, (self, score, treatment, None, False), _CONTEXT)

    def estimate_att(self, y, score, treatment):
        """Match, then estimate the average treatment effect on the treated.

        Returns
        -------
        att : float
        stderr : float
        """
        return _CALL(MATCH, (self, score, treatment, y, True), _CONTEXT)

    def att_interval(self, alpha=0.05):
        """Normal confidence interval of the fitted ATT at level ``1 - alpha``."""
        return _CALL(INTERVAL, (self.att_, self.att_stderr_, alpha), _CONTEXT)


class _MetaLearner(_CheckMixin):
    """The shared methods of the S-, T- and X-learner (one native call each)."""

    # `device=` runs this class on the GPU or the CPU from one fitted state held in the instance dictionary, so
    # `check` hands that state to its other-device twin (bindings/mojolearn/_check_both.py `on_device`; lane
    # fault-verify, 2026-12-02: without it `check` looked for a save and compared nothing)
    _mojolearn_device = True

    _kind = _META_S

    # scikit-learn's estimator surface (lane tfix-c, 2026-12-05, Andrew: every public class with fit has it): the
    # constructor-signature `get_params` / `set_params` of _mode.ParamsMixin (its native parameter schema, connected
    # when this module loads; `set_params` rebuilds through the constructor and drops a fit, as every package
    # estimator's does) and the tag methods of _mode.SklearnTagsMixin, taken as the digest properties are taken from
    # CheckMixin. Nothing per call.
    _get_param_names = vars(_ParamsMixin)["_get_param_names"]
    get_params = vars(_ParamsMixin)["get_params"]
    set_params = vars(_ParamsMixin)["set_params"]
    __sklearn_tags__ = vars(_SklearnTagsMixin)["__sklearn_tags__"]
    __sklearn_is_fitted__ = vars(_SklearnTagsMixin)["__sklearn_is_fitted__"]

    def vendor_used(self):
        """The backend this estimator runs on.

        Returns
        -------
        str
            ``'cpu'`` for a ``device="cpu"`` estimator or a CPU-only installation, otherwise this installation's
            vendor (``'metal'``, ``'cuda'`` or ``'hip'``), read from the compiled binary the estimator's calls use.
        """
        return _CALL(VENDOR_USED, (self,), _CONTEXT)

    def fit(self, Y, T, *, X, inference=None):
        """Fit the learner.

        Parameters
        ----------
        Y : array-like of shape (n_samples,)
            Outcome.
        T : array-like of shape (n_samples,)
            Treatment indicator (0 or 1); each arm needs at least two rows.
        X : array-like of shape (n_samples, n_features)
            Covariates.
        inference : None, default None
            Must be None.

        Returns
        -------
        self
        """
        return _CALL(META_FIT, (self, self._kind, Y, T, X, inference), _CONTEXT)

    def effect(self, X=None, *, T0=0, T1=1):
        """Conditional average treatment effect of each row of ``X``.

        Returns
        -------
        effect : Array of shape (n_rows,), float64
        """
        return _CALL(META_EFFECT, (self, self._kind, X, False, T0, T1), _CONTEXT)

    def ate(self, X=None, *, T0=0, T1=1):
        """Mean of ``effect(X)``.

        Returns
        -------
        ate : float
        """
        return _CALL(META_EFFECT, (self, self._kind, X, True, T0, T1), _CONTEXT)

    def predict(self, X):
        """Conditional average treatment effect of each row of ``X`` (causalml's name for ``effect``)."""
        return _CALL(META_EFFECT, (self, self._kind, X, False, 0, 1), _CONTEXT)


class SLearner(_MetaLearner):
    """S-learner: one outcome model with the treatment as a feature.

    Follows econml's ``SLearner``. The model is fitted on ``[X, T]``; the effect is ``f(x, 1) - f(x, 0)``, which for
    a linear model is the coefficient of ``T`` on every row. econml requires ``overall_model``; here None is
    ``LinearRegression()``.

    Parameters
    ----------
    overall_model : LinearRegression, Ridge or None, default None
        Mojolearn regressor whose parameters fit the outcome model.
    categories : 'auto', default 'auto'
        The treatment is 0 or 1.
    allow_missing : bool, default False
        Must be False.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs: None on this installation's device, 'gpu' on the GPU (it requires a GPU
        installation), 'cpu' on the CPU. Every device returns the same bits.

    Attributes
    ----------
    models_coef_ : Array of shape (1, n_features + 2), float32
        The model's coefficients on ``X`` and ``T``, then its intercept.
    n_features_in_ : int

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn.causal import SLearner
    >>> X = np.arange(8, dtype=np.float32).reshape(-1, 1)
    >>> T = np.array([0, 1] * 4)
    >>> est = SLearner().fit(X[:, 0] + 2.0 * T, T, X=X)
    """

    _kind = _META_S

    def __init__(self, *, overall_model=None, categories="auto", allow_missing=False, device=None):
        self.overall_model = overall_model
        self.categories = categories
        self.allow_missing = allow_missing
        self.device = device


class TLearner(_MetaLearner):
    """T-learner: one outcome model per arm.

    Follows econml's ``TLearner``: ``mu0`` is fitted on the control rows and ``mu1`` on the treated rows; the effect
    is ``mu1(x) - mu0(x)``. econml requires ``models``; here None is ``LinearRegression()`` for both arms.

    Parameters
    ----------
    models : LinearRegression, Ridge, a tuple of two of them, or None, default None
        Mojolearn regressor(s): one for both arms, or (control, treated).
    categories : 'auto', default 'auto'
    allow_missing : bool, default False
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs: None on this installation's device, 'gpu' on the GPU (it requires a GPU
        installation), 'cpu' on the CPU. Every device returns the same bits.

    Attributes
    ----------
    models_coef_ : Array of shape (2, n_features + 1), float32
        Rows ``mu0`` and ``mu1``: coefficients then intercept.
    n_features_in_ : int

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn.causal import TLearner
    >>> X = np.arange(8, dtype=np.float32).reshape(-1, 1)
    >>> T = np.array([0, 1] * 4)
    >>> cate = TLearner().fit(X[:, 0] * (1 + T), T, X=X).effect(X)
    """

    _kind = _META_T

    def __init__(self, *, models=None, categories="auto", allow_missing=False, device=None):
        self.models = models
        self.categories = categories
        self.allow_missing = allow_missing
        self.device = device


class XLearner(_MetaLearner):
    """X-learner of Kunzel, Sekhon, Bickel and Yu (2019).

    Follows econml's ``XLearner``. Stage one fits ``mu0`` and ``mu1`` as the T-learner and a propensity model ``g``;
    stage two fits ``tau1`` on the treated rows' imputed effects ``Y - mu0(X)`` and ``tau0`` on the control rows'
    ``mu1(X) - Y``. The effect is ``g(x) tau0(x) + (1 - g(x)) tau1(x)``. econml requires ``models``; here None is
    ``LinearRegression()``.

    Parameters
    ----------
    models : LinearRegression, Ridge, a tuple of two of them, or None, default None
        Outcome models: one for both arms, or (control, treated).
    cate_models : LinearRegression, Ridge, a tuple of two of them, or None, default None
        Models of the imputed effects; None uses ``models``.
    propensity_model : LogisticRegression, LogisticRegressionPropensityModel or None, default None
        None is ``LogisticRegression()``, econml's default.
    categories : 'auto', default 'auto'
    allow_missing : bool, default False
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs: None on this installation's device, 'gpu' on the GPU (it requires a GPU
        installation), 'cpu' on the CPU. Every device returns the same bits.

    Attributes
    ----------
    models_coef_ : Array of shape (5, n_features + 1), float32
        Rows ``mu0``, ``mu1``, ``tau0``, ``tau1`` and the propensity model: coefficients then intercept.
    n_features_in_ : int

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn.causal import XLearner
    >>> rng = np.random.default_rng(0)
    >>> X = rng.normal(size=(200, 2)).astype(np.float32)
    >>> T = (rng.random(200) < 0.4).astype(np.int64)
    >>> cate = XLearner().fit(X[:, 0] + T * (1.0 + X[:, 1]), T, X=X).effect(X[:5])
    """

    _kind = _META_X

    def __init__(self, *, models=None, cate_models=None, propensity_model=None, categories="auto",
                 allow_missing=False, device=None):
        self.models = models
        self.cate_models = cate_models
        self.propensity_model = propensity_model
        self.categories = categories
        self.allow_missing = allow_missing
        self.device = device


def uplift_curve(y_true, uplift, treatment, *, device=None):
    """Uplift curve, as scikit-uplift's ``uplift_curve``.

    Rows are taken in order of decreasing ``uplift``; at the end of every run of equal uplift the curve is
    ``(mean y of treated - mean y of control) * k`` over the first ``k`` rows (a mean over no rows is 0). The curve
    starts at (0, 0).

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        Outcome.
    uplift : array-like of shape (n_samples,)
        Predicted uplift.
    treatment : array-like of shape (n_samples,)
        Treatment indicator (0 or 1).
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs: None on this installation's device, 'gpu' on the GPU (it requires a GPU
        installation), 'cpu' on the CPU. Every device returns the same bits.

    Returns
    -------
    x : Array of shape (n_points,), float64
        Number of rows targeted.
    y : Array of shape (n_points,), float64
        Curve value.

    Examples
    --------
    >>> from mojolearn.causal import uplift_curve
    >>> x, y = uplift_curve([1, 0, 1, 0], [0.9, 0.5, 0.3, 0.1], [1, 1, 0, 0])
    """
    return _CALL(UPLIFT_CURVE, (_CURVE_UPLIFT, y_true, uplift, treatment, True, device), _CONTEXT)


def qini_curve(y_true, uplift, treatment, *, device=None):
    """Qini curve, as scikit-uplift's ``qini_curve``: ``y_t - y_c * n_t / n_c`` over the first ``k`` rows in order
    of decreasing uplift (sums of the outcome and counts of the treated and control rows among them).
    ``device`` is as in :func:`uplift_curve`.

    Returns
    -------
    x, y : Array of shape (n_points,), float64
    """
    return _CALL(UPLIFT_CURVE, (_CURVE_QINI, y_true, uplift, treatment, True, device), _CONTEXT)


def perfect_uplift_curve(y_true, treatment, *, device=None):
    """Uplift curve of the ideal ordering of a binary outcome, as scikit-uplift's ``perfect_uplift_curve``.
    ``device`` is as in :func:`uplift_curve`.

    Returns
    -------
    x, y : Array of shape (n_points,), float64
    """
    return _CALL(UPLIFT_CURVE, (_CURVE_PERFECT_UPLIFT, y_true, None, treatment, True, device), _CONTEXT)


def perfect_qini_curve(y_true, treatment, negative_effect=True, *, device=None):
    """Qini curve of the ideal ordering of a binary outcome, as scikit-uplift's ``perfect_qini_curve``.
    ``device`` is as in :func:`uplift_curve`.

    Returns
    -------
    x, y : Array of shape (3,), float64
    """
    return _CALL(UPLIFT_CURVE, (_CURVE_PERFECT_QINI, y_true, None, treatment, negative_effect, device), _CONTEXT)


def uplift_auc_score(y_true, uplift, treatment, *, device=None):
    """Normalized area under the uplift curve, as scikit-uplift's ``uplift_auc_score``: (area - baseline) /
    (perfect area - baseline), areas by the trapezoid rule. ``y_true`` must be binary.

    Parameters
    ----------
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs: None on this installation's device, 'gpu' on the GPU (it requires a GPU
        installation), 'cpu' on the CPU. Every device returns the same bits.

    Returns
    -------
    score : float
    """
    return _CALL(UPLIFT_SCORE, (_SCORE_UPLIFT, y_true, uplift, treatment, True, device), _CONTEXT)


def qini_auc_score(y_true, uplift, treatment, negative_effect=True, *, device=None):
    """Normalized area under the Qini curve, as scikit-uplift's ``qini_auc_score``. ``y_true`` must be binary.

    Parameters
    ----------
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs: None on this installation's device, 'gpu' on the GPU (it requires a GPU
        installation), 'cpu' on the CPU. Every device returns the same bits.

    Returns
    -------
    score : float
    """
    return _CALL(UPLIFT_SCORE, (_SCORE_QINI, y_true, uplift, treatment, negative_effect, device), _CONTEXT)
