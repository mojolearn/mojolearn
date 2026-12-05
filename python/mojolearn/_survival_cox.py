# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The Cox proportional hazards model (lane survival-2, 2026-11-29).

Every public method is one native call of the survival family's entry (`_survival_door.py`,
bindings/survival_cox_door.mojo), which reads the inputs, runs survival/cox.mojo on the host cores and publishes the
results. The fit and the predictions run on the device or on the CPU from the same native steps (float64 on both).
"""
from ._survival_door import CALL as _CALL, CONTEXT as _CONTEXT, COX_FIT, COX_PREDICT
from ._survival import StatisticalResult
from ._mode import DigestMixin as _DigestMixin

__all__ = ["CoxPHFitter"]

# the read kinds of bindings/survival_cox_door.mojo `survival_cox_predict`
_PARTIAL_HAZARD = 0
_LOG_PARTIAL_HAZARD = 1
_CUMULATIVE_HAZARD = 2
_SURVIVAL_FUNCTION = 3
_MEDIAN = 4
_PERCENTILE = 5
_EXPECTATION = 6
_LR_TEST = 7


class CoxPHFitter(_DigestMixin):
    """Cox proportional hazards regression.

    Follows lifelines' ``CoxPHFitter``: the coefficients maximize the partial likelihood by Newton-Raphson with
    lifelines' step-size control, on covariates centred and divided by their standard deviation; the baseline
    hazard is Breslow's. Computation is float64 on the GPU or the CPU, with the same result on every device.

    Parameters
    ----------
    alpha : float, default 0.05
        Confidence intervals cover each coefficient with level ``1 - alpha``.
    baseline_estimation_method : {'breslow'}, default 'breslow'
        The baseline hazard estimator. The spline and piecewise baselines are not available and raise ValueError.
    penalizer : float or array-like of shape (n_features,), default 0.0
        Strength of the penalty on the standardized coefficients, as lifelines:
        ``n_samples * penalizer * ((1 - l1_ratio) / 2 * beta**2 + l1_ratio * |beta|)`` summed over the coefficients
        (the absolute value smoothed as lifelines does), subtracted from the log partial likelihood.
    strata : array-like of shape (n_samples,) or None, default None
        Stratum label of each training subject (each stratum has its own baseline hazard), as an alternative to
        ``fit(strata=...)``; giving both raises ValueError. lifelines names DataFrame columns here; this estimator
        takes the labels themselves.
    l1_ratio : float, default 0.0
        Share of the penalty that is the L1 term (elastic net); 0 is ridge.
    n_baseline_knots, knots, breakpoints : None, default None
        Parameters of the spline and piecewise baselines, which are not available; must be None.
    ties : {'efron', 'breslow'}, default 'efron'
        Handling of tied event times in the partial likelihood (lifelines uses Efron's).
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs: None on this installation's device, 'gpu' on the GPU (it requires a GPU
        installation), 'cpu' on the CPU. Every device returns the same float64 result.

    Attributes
    ----------
    params_ : Array of shape (n_features,), float64
        The coefficients.
    hazard_ratios_ : Array of shape (n_features,), float64
        ``exp(params_)``.
    standard_errors_, variance_matrix_, confidence_intervals_ : Array
        Standard errors (robust when asked), the variance matrix (the inverse of the negative Hessian, as
        lifelines keeps it also for robust fits), and the ``(n_features, 2)`` intervals.
    summary : dict of Array
        lifelines' summary columns: coef, exp(coef), se(coef), the coefficient and hazard-ratio bounds, cmp to, z,
        p and -log2(p).
    baseline_timeline_ : Array of shape (n_times,)
        The unique durations, ascending.
    baseline_hazard_, baseline_cumulative_hazard_, baseline_survival_ : Array
        Breslow's baseline at each unique duration; shape ``(n_times, n_strata)`` when fitted with strata.
    timeline_ : Array
        Times at which predictions are given (the `timeline` passed to `fit`, or the unique durations).
    strata_ : list or None
        The stratum labels, in the column order of the baseline.
    log_likelihood_ : float
        Log partial likelihood of the fit (penalty subtracted, as lifelines).
    log_likelihood_null_ : float
        Log partial likelihood with every coefficient zero.
    concordance_index_ : float
        Harrell's concordance of the partial hazards with the durations.
    AIC_partial_ : float
        ``-2 * log_likelihood_ + 2 * n_features``.
    score_ : Array of shape (n_features,)
        Gradient of the penalized log partial likelihood at the fit (standardized units).
    norm_mean_, norm_std_ : Array of shape (n_features,)
        Column means and standard deviations used to standardize the covariates.
    iterations_ : int
        Newton-Raphson iterations.
    converged_ : bool
        Whether a convergence rule stopped the iterations (False: the step limit or the step size stopped them).
    n_samples_, n_features_in_, n_events_ : int
        Subjects, covariates and observed events of the fit.

    Examples
    --------
    >>> import mojolearn
    >>> X = [[0.0], [1.0], [0.5], [2.0], [1.5], [0.2]]
    >>> cph = mojolearn.CoxPHFitter().fit(X, [5, 3, 6, 2, 4, 8], [1, 1, 0, 1, 1, 0])
    >>> cph.params_.shape
    (1,)
    """

    # lifelines' positional order (alpha is one of its keyword arguments, after breakpoints) -- audit-api
    # py-out-owed: bindings/survival_cox_door.mojo:347 PACK computes hazard ratios, errors, z, p, intervals in the door
    def __init__(self, baseline_estimation_method="breslow", penalizer=0.0, strata=None, l1_ratio=0.0,
                 n_baseline_knots=None, knots=None, breakpoints=None, *, alpha=0.05, ties="efron", device=None):
        self.alpha = alpha
        self.baseline_estimation_method = baseline_estimation_method
        self.penalizer = penalizer
        self.strata = strata
        self.l1_ratio = l1_ratio
        self.n_baseline_knots = n_baseline_knots
        self.knots = knots
        self.breakpoints = breakpoints
        self.ties = ties
        self.device = device

    def fit(self, X, durations, event_observed=None, *, strata=None, weights=None, cluster=None, robust=False,
            initial_point=None, timeline=None, entry=None, fit_options=None, show_progress=False, batch_mode=None):
        """Fit the model.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Covariates of each subject.
        durations : array-like of shape (n_samples,)
            Time of the event or of censoring of each subject.
        event_observed : array-like of shape (n_samples,) or None, default None
            1 (or True) when the event was observed, 0 when censored. None means every event was observed.
        strata : array-like of shape (n_samples,) or None, default None
            Stratum label of each subject: each stratum has its own baseline hazard. Give strata here or to the
            constructor, not both.
        weights : array-like of shape (n_samples,) or None, default None
            Positive weight of each subject.
        cluster : array-like of shape (n_samples,) or None, default None
            Cluster label of each subject: the variance is the robust (sandwich) variance with the score
            residuals summed within clusters.
        robust : bool, default False
            Use the robust (sandwich) variance.
        initial_point : array-like of shape (n_features,) or None, default None
            Starting coefficients of the iterations, on the standardized covariates (zeros when None).
        timeline : array-like or None, default None
            Times at which predictions are reported (sorted); None uses the unique durations.
        entry : array-like of shape (n_samples,) or None, default None
            Time at which each subject entered the study (left truncation, lifelines' ``entry_col``): a subject is
            at risk on ``(entry, duration]``, so each entry must be before its duration.
        fit_options : dict or None, default None
            ``step_size`` (0.95), ``precision`` (1e-7), ``r_precision`` (1e-9) and ``max_steps`` (500) of the
            iterations.
        show_progress : bool, default False
            Must be False; read `iterations_` and `converged_` after the fit.
        batch_mode : bool or None, default None
            Accepted for lifelines compatibility and fixed: lifelines uses it to choose between two equivalent
            computations of the same likelihood; this estimator has one, so every value gives the same fit.

        Returns
        -------
        self : CoxPHFitter
            The fitted estimator.

        Raises
        ------
        ValueError
            If an input is not finite or has the wrong length, an event flag is not 0 or 1, a weight is not
            positive, a covariate is constant, or the Hessian stops being negative definite.
        """
        return _CALL(COX_FIT, (self, X, durations, event_observed, strata, weights, cluster, robust, initial_point,
                               timeline, entry, fit_options, show_progress, batch_mode), _CONTEXT)

    def predict_partial_hazard(self, X, *, strata=None):
        """``exp((x - norm_mean_) . params_)`` of each row of X.

        Returns
        -------
        Array of shape (n_samples,), float64
        """
        return _CALL(COX_PREDICT, (self, X, _PARTIAL_HAZARD, None, strata, None), _CONTEXT)

    def predict_log_partial_hazard(self, X, *, strata=None):
        """``(x - norm_mean_) . params_`` of each row of X."""
        return _CALL(COX_PREDICT, (self, X, _LOG_PARTIAL_HAZARD, None, strata, None), _CONTEXT)

    def predict_cumulative_hazard(self, X, times=None, *, strata=None):
        """Cumulative hazard of each row of X at the given times (default `timeline_`).

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        times : array-like or None, default None
            Times between the baseline's times read the baseline cumulative hazard by linear interpolation
            (outside them, its first or last value), as lifelines does.
        strata : array-like of shape (n_samples,) or None
            Stratum label of each row (required when the model was fitted with strata).

        Returns
        -------
        Array of shape (n_times, n_samples), float64
            One row per time, one column per subject (lifelines' layout).
        """
        return _CALL(COX_PREDICT, (self, X, _CUMULATIVE_HAZARD, times, strata, None), _CONTEXT)

    def predict_survival_function(self, X, times=None, *, strata=None):
        """Survival probability of each row of X at the given times (default `timeline_`).

        Returns
        -------
        Array of shape (n_times, n_samples), float64
        """
        return _CALL(COX_PREDICT, (self, X, _SURVIVAL_FUNCTION, times, strata, None), _CONTEXT)

    def predict_median(self, X, *, strata=None):
        """First time of `timeline_` at which each row's survival is at most 0.5 (``inf`` if never)."""
        return _CALL(COX_PREDICT, (self, X, _MEDIAN, None, strata, None), _CONTEXT)

    def predict_percentile(self, X, p=0.5, *, strata=None):
        """First time of `timeline_` at which each row's survival is at most `p` (``inf`` if never)."""
        return _CALL(COX_PREDICT, (self, X, _PERCENTILE, p, strata, None), _CONTEXT)

    def predict_expectation(self, X, *, strata=None):
        """The trapezoid integral of each row's survival over `timeline_`."""
        return _CALL(COX_PREDICT, (self, X, _EXPECTATION, None, strata, None), _CONTEXT)

    def log_likelihood_ratio_test(self):
        """Likelihood-ratio test of the fitted model against the model with every coefficient zero.

        Returns
        -------
        result : StatisticalResult
            With `test_statistic`, `p_value` and `degrees_of_freedom` (the number of covariates).
        """
        return _CALL(COX_PREDICT, (self, None, _LR_TEST, None, None, StatisticalResult()), _CONTEXT)
