# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Competing risks and parametric survival models.

Every public method is one native call of the survx family's entry (bindings/mojolearn/_survx_door.py,
bindings/survx_family_door.mojo), which reads the inputs, runs the family's Mojo code in float64 on the host cores
or, for a GPU call, on the family's GPU image (the survx reads and AFT fits) and the survival family's GPU image
(the Cox steps of the Fine-Gray and cause-specific fits), and publishes the results (lane nf-survx, 2026-12-01;
GPU-gap round, lane cov-nf-b).
"""
from ._survx_door import CALL as _CALL, CONTEXT as _CONTEXT
from ._survx_door import AJ_FIT, AJ_AT, FG_FIT, FG_PREDICT, CS_FIT, CS_PREDICT, AFT_FIT, AFT_PREDICT, VENDOR_USED
from ._mode import CheckMixin as _CheckMixin, ParamsMixin as _ParamsMixin, SklearnTagsMixin as _SklearnTagsMixin
from . import _digest_rows_survx  # noqa: F401 - this family's digest rows, before its classes (lane cov-nf-b)
from ._survx_rsf import RandomSurvivalForest  # lane nf-portfolio-rsf (2026-12-01)

__all__ = ["AalenJohansenFitter", "FineGrayFitter", "CauseSpecificCoxFitter", "WeibullAFTFitter",
           "ExponentialAFTFitter", "LogNormalAFTFitter", "LogLogisticAFTFitter", "RandomSurvivalForest"]

# the model kinds and reads of survx/aft.mojo (AFT_*)
_WEIBULL = 0
_EXPONENTIAL = 1
_LOGNORMAL = 2
_LOGLOGISTIC = 3
_SURVIVAL = 0
_CUMULATIVE_HAZARD = 1
_PERCENTILE = 2
_EXPECTATION = 3


class AalenJohansenFitter(_CheckMixin):
    """Aalen-Johansen estimate of the cumulative incidence of one cause among competing risks.

    Follows lifelines' ``AalenJohansenFitter``: the probability of having had an event of the cause of interest by
    each time, when subjects can also fail from other causes (which remove them from risk) or be right-censored,
    with a delta-method variance and a pointwise band. Computation is float64.

    Parameters
    ----------
    alpha : float, default 0.05
        The band covers the cumulative incidence with level ``1 - alpha``.
    jitter_level : float, default 0.0001
        Accepted for lifelines compatibility and fixed: lifelines moves event times that two causes share by a
        random amount; here a time's events of every cause are counted at that time, which is the estimator's
        definition at a tie, so nothing is moved and the value has no effect.
    seed : int or None, default None
        Accepted for lifelines compatibility and fixed (see `jitter_level`): nothing is drawn.
    calculate_variance : bool, default True
        Compute `variance_` and `confidence_interval_`.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs: the installation's device (None), the GPU or the CPU. In ``identical`` mode
        every device gives the same bits.

    Attributes
    ----------
    timeline_ : Array of shape (n_times,), float64
        Times at which the estimate is given: the unique durations and entry times, or the sorted `timeline`.
    cumulative_density_ : Array of shape (n_times,), float64
        Estimated cumulative incidence of the cause of interest at each time.
    variance_ : Array of shape (n_times,), float64
        Delta-method variance of the estimate (when `calculate_variance`).
    confidence_interval_ : Array of shape (n_times, 2), float64
        Lower and upper band on the log(-log) scale (when `calculate_variance`).
    event_table_ : Array of shape (n_unique_times, 7), float64
        One row per unique time: the time, subjects removed, events of any cause, events of the cause of
        interest, censored, entering, and at risk, all weighted.
    event_of_interest_ : int
        The cause the estimate is for.
    timeline, event_table : Array
        lifelines' names for `timeline_` and `event_table_`.
    alpha_ : float
        Level used by the last fit.
    label_ : str
        Name of the estimate.
    n_samples_ : int
        Number of subjects in the fit.
    digest_ : str
        The hash of the fitted state that decides this estimate's answers, the same on every machine within one
        Mojolearn version; `training_digest_` hashes the fit's records (none: the estimate has no iterations).

    Examples
    --------
    >>> import mojolearn
    >>> aj = mojolearn.AalenJohansenFitter().fit([1, 2, 3, 4], [1, 2, 1, 0], event_of_interest=1)
    >>> round(float(aj.cumulative_density_[-1]), 6)
    0.5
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

    def __init__(self, alpha=0.05, jitter_level=0.0001, seed=None, calculate_variance=True, *, device=None):
        self.alpha = alpha
        self.jitter_level = jitter_level
        self.seed = seed
        self.calculate_variance = calculate_variance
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

    def fit(self, durations, event_observed, event_of_interest, timeline=None, entry=None, label=None, alpha=None,
            ci_labels=None, weights=None):
        """Estimate the cumulative incidence of `event_of_interest`.

        Parameters
        ----------
        durations : array-like of shape (n_samples,)
            Time of the event or of censoring of each subject.
        event_observed : array-like of shape (n_samples,)
            0 for a censored subject, k > 0 for an event of cause k (whole numbers).
        event_of_interest : int
            The cause to estimate; it must be one of the codes in `event_observed`.
        timeline : array-like or None, default None
            Times at which to report the estimate (sorted). None uses the unique durations and entry times.
        entry : array-like of shape (n_samples,) or None, default None
            Time each subject entered the study (left truncation); each must be at most its duration.
        label : str or None, default None
            Name of the estimate (``"AJ_estimate"`` when None).
        alpha : float or None, default None
            Band level for this fit; None keeps the constructor's.
        ci_labels : tuple of two str or None, default None
            Names of the lower and upper band, kept as `ci_labels_`.
        weights : array-like of shape (n_samples,) or None, default None
            Positive weight of each subject.

        Returns
        -------
        self : AalenJohansenFitter
            The fitted estimator.

        Raises
        ------
        ValueError
            If an input is not finite or has the wrong length, a code is not a whole number >= 0, the cause of
            interest is not among the codes, a weight is not positive, or an entry time is after its duration.
        """
        return _CALL(AJ_FIT, (self, durations, event_observed, event_of_interest, timeline, entry, label, alpha,
                              ci_labels, weights), _CONTEXT)

    def cumulative_density_at_times(self, times, label=None):
        """Cumulative incidence at the given times (a step function, 0 before the first time).

        Parameters
        ----------
        times : float or array-like of shape (n_times,)
            Times to read.
        label : str or None, default None
            lifelines' name for its returned Series; the result here is an Array, so the value has no effect.

        Returns
        -------
        incidence : float or Array of shape (n_times,), float64
        """
        return _CALL(AJ_AT, (self, times), _CONTEXT)


class FineGrayFitter(_CheckMixin):
    """Fine-Gray proportional subdistribution hazards regression for one cause among competing risks.

    The coefficients describe the effect of the covariates on the cumulative incidence of the cause of interest.
    Subjects who fail from another cause stay in the risk set after their event with a weight that falls as the
    censoring distribution does (inverse probability of censoring weights); the model is the weighted Cox model of
    those rows, fitted by the same Newton-Raphson iterations as ``CoxPHFitter``. Computation is float64 on every device.

    Parameters
    ----------
    penalizer : float or array-like, default 0.0
        Elastic-net penalty on the standardized coefficients, as in ``CoxPHFitter``.
    l1_ratio : float, default 0.0
        Share of the penalty that is L1.
    alpha : float, default 0.05
        Confidence level of the intervals is ``1 - alpha``.
    ties : {'breslow', 'efron'}, default 'breslow'
        Handling of tied event times. Breslow is the method of the original Fine-Gray estimator.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs: the installation's device (None), the GPU or the CPU. In ``identical`` mode
        every device gives the same bits.

    Attributes
    ----------
    params_ : Array of shape (n_features,), float64
        Coefficients (log subdistribution hazard ratios).
    standard_errors_, confidence_intervals_, variance_matrix_, summary
        As in ``CoxPHFitter``; with ``robust=True`` the standard errors are the sandwich estimate over subjects.
    baseline_timeline_, baseline_hazard_, baseline_cumulative_hazard_ : Array
        Breslow baseline of the subdistribution hazard (at the covariate means).
    log_likelihood_ : float
        Weighted partial log-likelihood at the fit.
    event_of_interest_ : int
        The cause the model is for.
    causes_ : Array of shape (n_causes,), float64
        The distinct causes in the data.
    n_samples_ : int
        Number of subjects.
    n_rows_ : int
        Number of weighted rows the subjects were written as.
    digest_ : str
        The hash of the fitted state that decides this model's answers, the same on every machine within one
        Mojolearn version; `training_digest_` hashes the fit's records (the score, log-likelihoods, concordance,
        iterations and convergence).

    Examples
    --------
    >>> import mojolearn
    >>> fg = mojolearn.FineGrayFitter().fit([[0.1], [0.7], [0.3], [0.9], [0.5], [0.2]], [2, 3, 4, 5, 6, 7],
    ...                                     [1, 2, 1, 0, 1, 2], event_of_interest=1)
    >>> fg.params_.shape
    (1,)
    """

    # The Cox model's fields the fit reads that this estimator fixes (the Breslow baseline, no strata or knots).
    baseline_estimation_method = "breslow"
    strata = None
    n_baseline_knots = None
    knots = None
    breakpoints = None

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

    def __init__(self, penalizer=0.0, l1_ratio=0.0, *, alpha=0.05, ties="breslow", device=None):
        self.penalizer = penalizer
        self.l1_ratio = l1_ratio
        self.alpha = alpha
        self.ties = ties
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

    def fit(self, X, durations, event_observed, event_of_interest, *, weights=None, robust=True, fit_options=None):
        """Fit the model.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Covariates of each subject.
        durations : array-like of shape (n_samples,)
            Time of the event or of censoring of each subject (positive).
        event_observed : array-like of shape (n_samples,)
            0 for a censored subject, k > 0 for an event of cause k (whole numbers).
        event_of_interest : int
            The cause to model; it must be one of the codes in `event_observed`.
        weights : array-like of shape (n_samples,) or None, default None
            Positive weight of each subject.
        robust : bool, default True
            Standard errors from the sandwich estimate with each subject's rows as one cluster.
        fit_options : dict or None, default None
            ``step_size``, ``precision``, ``r_precision`` and ``max_steps`` of the iterations, as in
            ``CoxPHFitter``.

        Returns
        -------
        self : FineGrayFitter
            The fitted estimator.

        Raises
        ------
        ValueError
            If an input is not finite or has the wrong length, a duration is not positive, a code is not a whole
            number >= 0, the cause of interest is not among the codes, a covariate is constant, or the iterations
            fail.
        """
        return _CALL(FG_FIT, (self, X, durations, event_observed, event_of_interest, weights, robust, fit_options),
                     _CONTEXT)

    def predict_cumulative_incidence(self, X, times=None):
        """Cumulative incidence of the cause of interest for each row of `X`.

        Parameters
        ----------
        X : array-like of shape (n_rows, n_features)
            Covariates.
        times : array-like or None, default None
            Times to read (sorted ascending in the result); None uses `timeline_`.

        Returns
        -------
        incidence : Array of shape (n_times, n_rows), float64
            One row per time, one column per subject.
        """
        return _CALL(FG_PREDICT, (self, X, times), _CONTEXT)


class _CauseCoxModel(_CheckMixin):
    """One cause's fitted Cox model inside ``CauseSpecificCoxFitter.fitters_``: the attributes of a fitted
    ``CoxPHFitter`` (``params_``, ``summary``, ``baseline_hazard_``, ...) and ``event_of_interest_``."""

    baseline_estimation_method = "breslow"
    strata = None
    n_baseline_knots = None
    knots = None
    breakpoints = None


class CauseSpecificCoxFitter(_CheckMixin):
    """Cause-specific Cox proportional hazards models for competing risks.

    One Cox model per cause, each treating the events of the other causes as censored, fitted by the same
    Newton-Raphson iterations as ``CoxPHFitter``; together they give each cause's cumulative incidence for a
    subject. Computation is float64 on every device.

    Parameters
    ----------
    penalizer : float or array-like, default 0.0
        Elastic-net penalty on the standardized coefficients of every model, as in ``CoxPHFitter``.
    l1_ratio : float, default 0.0
        Share of the penalty that is L1.
    alpha : float, default 0.05
        Confidence level of the intervals is ``1 - alpha``.
    ties : {'efron', 'breslow'}, default 'efron'
        Handling of tied event times.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs: the installation's device (None), the GPU or the CPU. In ``identical`` mode
        every device gives the same bits.

    Attributes
    ----------
    causes_ : Array of shape (n_causes,), float64
        The distinct causes, ascending.
    fitters_ : dict
        Cause -> its fitted model, with the attributes of a fitted ``CoxPHFitter``.
    params_ : Array of shape (n_causes, n_features), float64
        Coefficients of every cause's model.
    standard_errors_ : Array of shape (n_causes, n_features), float64
        Their standard errors.
    n_samples_ : int
        Number of subjects.
    digest_ : str
        The hash of the fitted state that decides this model's answers, the same on every machine within one
        Mojolearn version; `training_digest_` hashes the fit's records (each cause's model's score, log-likelihoods,
        iterations and convergence).

    Examples
    --------
    >>> import mojolearn
    >>> cs = mojolearn.CauseSpecificCoxFitter().fit([[0.1], [0.7], [0.3], [0.9], [0.5], [0.2]],
    ...                                             [2, 3, 4, 5, 6, 7], [1, 2, 1, 0, 2, 1])
    >>> cs.params_.shape
    (2, 1)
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

    def __init__(self, penalizer=0.0, l1_ratio=0.0, *, alpha=0.05, ties="efron", device=None):
        self.penalizer = penalizer
        self.l1_ratio = l1_ratio
        self.alpha = alpha
        self.ties = ties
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

    def fit(self, X, durations, event_observed, *, weights=None, entry=None, robust=False, fit_options=None):
        """Fit one Cox model per cause.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Covariates of each subject.
        durations : array-like of shape (n_samples,)
            Time of the event or of censoring of each subject.
        event_observed : array-like of shape (n_samples,)
            0 for a censored subject, k > 0 for an event of cause k (whole numbers).
        weights : array-like of shape (n_samples,) or None, default None
            Positive weight of each subject.
        entry : array-like of shape (n_samples,) or None, default None
            Time each subject entered the study (left truncation); each must be before its duration.
        robust : bool, default False
            Use the robust (sandwich) variance in every model.
        fit_options : dict or None, default None
            As in ``CoxPHFitter.fit``.

        Returns
        -------
        self : CauseSpecificCoxFitter
            The fitted estimator.
        """
        return _CALL(CS_FIT, (self, X, durations, event_observed, weights, entry, robust, fit_options,
                              _CauseCoxModel), _CONTEXT)

    def predict_cumulative_incidence(self, X, times=None, *, event_of_interest=None):
        """Cumulative incidence of one cause, or of every cause, for each row of `X`, from all the causes' models.

        The Aalen-Johansen estimate as R's ``survival`` package computes it for a multi-state Cox model: at each
        baseline time a row with no event yet has one with probability ``1 - exp(-A)``, ``A`` the sum of the
        causes' hazard steps there (scaled by the row's covariates), and that probability is shared among the
        causes in proportion to their hazard steps. Each incidence is between 0 and 1 and never decreases, and
        the incidences of all the causes sum to one minus the probability of no event, for any covariate value.

        Parameters
        ----------
        X : array-like of shape (n_rows, n_features)
            Covariates.
        times : array-like or None, default None
            Times to read (sorted ascending in the result); None uses the models' baseline times.
        event_of_interest : int or None, default None
            The cause to read; None reads every cause in ``causes_`` order.

        Returns
        -------
        incidence : Array of shape (n_times, n_rows), float64
            One row per time, one column per subject. With ``event_of_interest=None`` the shape is
            (n_causes, n_times, n_rows), the block of each cause equal to its own read.
        """
        return _CALL(CS_PREDICT, (self, X, times, event_of_interest), _CONTEXT)


class _AFTFitter(_CheckMixin):
    _KIND = _WEIBULL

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

    def __init__(self, alpha=0.05, penalizer=0.0, l1_ratio=0.0, fit_intercept=True, model_ancillary=False, *,
                 device=None):
        self.alpha = alpha
        self.penalizer = penalizer
        self.l1_ratio = l1_ratio
        self.fit_intercept = fit_intercept
        self.model_ancillary = model_ancillary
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

    def fit(self, X, durations, event_observed=None, *, weights=None, ancillary=False, fit_options=None,
            initial_point=None):
        """Fit the model by maximum likelihood.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features) or None
            Covariates of each subject; None fits the intercept-only model.
        durations : array-like of shape (n_samples,)
            Time of the event or of censoring of each subject (positive).
        event_observed : array-like of shape (n_samples,) or None, default None
            1 (or True) when the event was observed, 0 when censored. None means every event was observed.
        weights : array-like of shape (n_samples,) or None, default None
            Positive weight of each subject.
        ancillary : bool, default False
            Must be False: the scale parameter has an intercept only.
        fit_options : dict or None, default None
            ``precision`` (1e-7), ``r_precision`` (1e-9) and ``max_steps`` (500) of the Newton iterations.
        initial_point : None
            Must be None: the iterations start from the intercept at the weighted mean log duration.

        Returns
        -------
        self
            The fitted estimator.

        Raises
        ------
        ValueError
            If an input is not finite or has the wrong length, a duration is not positive, an event flag is not
            0 or 1, a weight is not positive, a covariate is constant, or the iterations fail.
        """
        return _CALL(AFT_FIT, (self, self._KIND, X, durations, event_observed, weights, ancillary, fit_options,
                               initial_point), _CONTEXT)

    def predict_survival_function(self, X, times=None):
        """Survival probability of each row of `X`.

        Parameters
        ----------
        X : array-like of shape (n_rows, n_features)
            Covariates.
        times : array-like or None, default None
            Times to read (sorted ascending in the result); None uses `timeline_`.

        Returns
        -------
        survival : Array of shape (n_times, n_rows), float64
        """
        return _CALL(AFT_PREDICT, (self, self._KIND, X, _SURVIVAL, times), _CONTEXT)

    def predict_cumulative_hazard(self, X, times=None):
        """Cumulative hazard of each row of `X` (minus the log of the survival probability).

        Parameters
        ----------
        X : array-like of shape (n_rows, n_features)
            Covariates.
        times : array-like or None, default None
            Times to read (sorted ascending in the result); None uses `timeline_`.

        Returns
        -------
        cumulative_hazard : Array of shape (n_times, n_rows), float64
        """
        return _CALL(AFT_PREDICT, (self, self._KIND, X, _CUMULATIVE_HAZARD, times), _CONTEXT)

    def predict_percentile(self, X, p=0.5):
        """Time at which the survival probability of each row falls to `p`.

        Parameters
        ----------
        X : array-like of shape (n_rows, n_features)
            Covariates.
        p : float, default 0.5
            Survival probability in (0, 1).

        Returns
        -------
        time : Array of shape (n_rows,), float64
        """
        return _CALL(AFT_PREDICT, (self, self._KIND, X, _PERCENTILE, p), _CONTEXT)

    def predict_median(self, X):
        """Median survival time of each row of `X` (`predict_percentile` at 0.5)."""
        return _CALL(AFT_PREDICT, (self, self._KIND, X, _PERCENTILE, 0.5), _CONTEXT)

    def predict_expectation(self, X):
        """Expected survival time of each row of `X` (``inf`` where it is infinite).

        Parameters
        ----------
        X : array-like of shape (n_rows, n_features)
            Covariates.

        Returns
        -------
        expectation : Array of shape (n_rows,), float64
        """
        return _CALL(AFT_PREDICT, (self, self._KIND, X, _EXPECTATION, None), _CONTEXT)


_AFT_PARAMS = """
    Parameters
    ----------
    alpha : float, default 0.05
        Confidence level of the intervals is ``1 - alpha``.
    penalizer : float, default 0.0
        L2 penalty on the standardized coefficients (not on the intercepts), scaled per unit of weight as in
        lifelines.
    l1_ratio : float, default 0.0
        Must be 0: the parametric models take an L2 penalty only.
    fit_intercept : bool, default True
        Must be True.
    model_ancillary : bool, default False
        Must be False: the scale parameter has an intercept only.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs: the installation's device (None), the GPU or the CPU. In ``identical`` mode
        every device gives the same bits.

    Attributes
    ----------
    params_ : Array of shape (n_params,), float64
        Coefficients in the order of `param_names_`: the covariates' and the intercept of the location, then the
        intercept of the ancillary parameter.
    param_names_ : tuple of (str, str)
        lifelines' (parameter, covariate) names of `params_`; covariates are named ``x0``, ``x1``, ...
    standard_errors_ : Array of shape (n_params,), float64
    variance_matrix_ : Array of shape (n_params, n_params), float64
    confidence_intervals_ : Array of shape (n_params, 2), float64
    summary : dict
        lifelines' summary columns (``coef``, ``exp(coef)``, ``se(coef)``, the bounds, ``z``, ``p``, ``-log2(p)``),
        each an Array.
    log_likelihood_ : float
        Log-likelihood of the durations at the fit (with the penalty when one is given).
    AIC_, BIC_ : float
        Information criteria.
    timeline_ : Array
        The unique durations, the default times of the curve predictions.
    iterations_ : int
        Newton iterations taken.
    converged_ : bool
        Whether a convergence test stopped the iterations.
    n_samples_ : int
        Number of subjects.
    digest_ : str
        The hash of the fitted state that decides this model's answers, the same on every machine within one
        Mojolearn version; `training_digest_` hashes the fit's records (the score, log-likelihood, criteria,
        iterations and convergence).
"""


class WeibullAFTFitter(_AFTFitter):
    __doc__ = """Weibull accelerated failure time regression.

    Follows lifelines' ``WeibullAFTFitter``: ``S(t | x) = exp(-(t / lambda(x)) ** rho)`` with
    ``log lambda(x) = intercept + x . beta`` (the ``lambda_`` coefficients) and ``log rho`` an intercept (``rho_``).
    The coefficients maximize the likelihood by Newton's method on the standardized covariates. Computation is
    float64 on every device.
""" + _AFT_PARAMS + """
    Examples
    --------
    >>> import mojolearn
    >>> m = mojolearn.WeibullAFTFitter().fit([[0.1], [0.7], [0.3], [0.9], [0.5]], [2.0, 3.0, 4.0, 5.0, 6.0])
    >>> m.params_.shape
    (3,)
    """
    _KIND = _WEIBULL


class ExponentialAFTFitter(_AFTFitter):
    __doc__ = """Exponential accelerated failure time regression.

    The Weibull model with its shape fixed at 1: ``S(t | x) = exp(-t / lambda(x))`` with
    ``log lambda(x) = intercept + x . beta`` (the ``lambda_`` coefficients). Computation is float64 on every device.
""" + _AFT_PARAMS + """
    Examples
    --------
    >>> import mojolearn
    >>> m = mojolearn.ExponentialAFTFitter().fit([[0.1], [0.7], [0.3], [0.9], [0.5]], [2.0, 3.0, 4.0, 5.0, 6.0])
    >>> m.params_.shape
    (2,)
    """
    _KIND = _EXPONENTIAL


class LogNormalAFTFitter(_AFTFitter):
    __doc__ = """Log-normal accelerated failure time regression.

    Follows lifelines' ``LogNormalAFTFitter``: ``log T`` is normal with mean ``mu(x) = intercept + x . beta``
    (the ``mu_`` coefficients) and standard deviation ``sigma``, ``log sigma`` an intercept (``sigma_``).
    Computation is float64 on every device.
""" + _AFT_PARAMS + """
    Examples
    --------
    >>> import mojolearn
    >>> m = mojolearn.LogNormalAFTFitter().fit([[0.1], [0.7], [0.3], [0.9], [0.5]], [2.0, 3.0, 4.0, 5.0, 6.0])
    >>> m.params_.shape
    (3,)
    """
    _KIND = _LOGNORMAL


class LogLogisticAFTFitter(_AFTFitter):
    __doc__ = """Log-logistic accelerated failure time regression.

    Follows lifelines' ``LogLogisticAFTFitter``: ``S(t | x) = 1 / (1 + (t / alpha(x)) ** beta)`` with
    ``log alpha(x) = intercept + x . beta`` (the ``alpha_`` coefficients) and ``log beta`` an intercept
    (``beta_``). Computation is float64 on every device.
""" + _AFT_PARAMS + """
    Examples
    --------
    >>> import mojolearn
    >>> m = mojolearn.LogLogisticAFTFitter().fit([[0.1], [0.7], [0.3], [0.9], [0.5]], [2.0, 3.0, 4.0, 5.0, 6.0])
    >>> m.params_.shape
    (3,)
    """
    _KIND = _LOGLOGISTIC
