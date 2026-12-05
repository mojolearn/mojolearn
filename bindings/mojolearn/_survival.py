# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Survival analysis: the Kaplan-Meier estimator and the log-rank tests (lane survival-1, 2026-11-29).

Every public method is one native call of the survival family's entry (bindings/mojolearn/_survival_door.py,
bindings/survival_family_door.mojo, then bindings/survival_native_door.mojo), which reads the inputs, runs
survival/km.mojo or survival/logrank.mojo on the host cores and publishes the results. The family has its own
host binding since lane survival-2; the public names are read through `mojolearn.__init__._LAZY_NAMES`.
"""
from ._survival_door import CALL as _CALL, CONTEXT as _CONTEXT, KM_FIT, KM_AT, LOGRANK, LOGRANK_TWO
# `digest_` / `training_digest_` (lane cov-audit-all, 2026-12-01): the shared property objects, read only when asked
from ._mode import DigestMixin as _DigestMixin

__all__ = ["KaplanMeierFitter", "StatisticalResult", "logrank_test", "multivariate_logrank_test"]

# the read kinds of bindings/survival_native_door.mojo `survival_km_at`
_AT_SURVIVAL = 0
_AT_CDF = 1
_AT_PERCENTILE = 2
_AT_RISK_COUNTS = 3


class KaplanMeierFitter(_DigestMixin):
    """Kaplan-Meier estimate of a survival function.

    Follows lifelines' ``KaplanMeierFitter``: the product-limit estimate of the probability of surviving past each
    time, from durations that may be right-censored and left-truncated, with Greenwood's variance and a
    pointwise confidence band. Computation is float64 on the CPU.

    Parameters
    ----------
    alpha : float, default 0.05
        The band covers the survival probability with level ``1 - alpha``.
    label : str or None, default None
        Name of the estimate, kept as `label_` (``"KM_estimate"`` when None).
    ci_transform : {'log-log', 'log', 'plain'}, default 'log-log'
        Scale of the band: 'log-log' is lifelines' exponential Greenwood band, 'log' is symmetric on the log of
        the survival probability, 'plain' is symmetric on the probability itself (clipped to [0, 1]).
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs: None on this installation's device, 'gpu' on the GPU (it requires a GPU
        installation), 'cpu' on the CPU. Every device returns the same float64 result.

    Attributes
    ----------
    timeline_ : Array of shape (n_times,), float64
        Times at which the estimate is given: the unique durations and entry times, or the sorted `timeline`
        passed to `fit`.
    survival_function_ : Array of shape (n_times,), float64
        Estimated probability of surviving past each time.
    cumulative_density_ : Array of shape (n_times,), float64
        One minus the survival function.
    variance_ : Array of shape (n_times,), float64
        Greenwood's sum ``sum d / (n (n - d))`` at each time (the relative variance of the estimate).
    confidence_interval_ : Array of shape (n_times, 2), float64
        Lower and upper band at each time.
    event_table_ : Array of shape (n_unique_times, 6), float64
        One row per unique time: the time, the subjects removed, observed (events), censored, entering, and at
        risk, all weighted.
    median_survival_time_ : float
        First time at which the survival function is at most 0.5 (``inf`` if never). The estimate is the
        exponential of a float64 sum of logarithms, as in lifelines, so a curve that is exactly one half in exact
        arithmetic is compared after that rounding and may sit one unit in the last place on either side of 0.5.
    median_confidence_interval_ : Array of shape (2,), float64
        The same time read on the lower and on the upper band.
    timeline, event_table : Array
        lifelines' names for `timeline_` and `event_table_` (the same objects).
    confidence_interval_survival_function_ : Array of shape (n_times, 2), float64
        lifelines' second name for `confidence_interval_`.
    confidence_interval_cumulative_density_ : Array of shape (n_times, 2), float64
        The band of the cumulative density: ``1 - upper`` and ``1 - lower`` at each time.
    alpha_ : float
        Level used by the last fit.
    label_ : str
        Name of the estimate.
    ci_labels_ : tuple or None
        The `ci_labels` passed to `fit`.
    n_samples_ : int
        Number of subjects in the fit.

    Examples
    --------
    >>> import mojolearn
    >>> km = mojolearn.KaplanMeierFitter().fit([5, 6, 6, 2, 4, 4], [1, 0, 0, 1, 1, 1])
    >>> km.median_survival_time_
    4.0
    """

    def __init__(self, alpha=0.05, label=None, *, ci_transform="log-log", device=None):
        self.alpha = alpha
        self.label = label
        self.ci_transform = ci_transform
        self.device = device

    def fit(self, durations, event_observed=None, timeline=None, entry=None, label=None, alpha=None,
            ci_labels=None, weights=None):
        """Estimate the survival function.

        Parameters
        ----------
        durations : array-like of shape (n_samples,)
            Time of the event or of censoring of each subject.
        event_observed : array-like of shape (n_samples,) or None, default None
            1 (or True) when the event was observed, 0 when the subject was censored. Boolean arrays are
            accepted (True is 1). None means every event
            was observed.
        timeline : array-like or None, default None
            Times at which to report the estimate (sorted). None uses the unique durations and entry times.
        entry : array-like of shape (n_samples,) or None, default None
            Time each subject entered the study (left truncation); each must be at most its duration. None means
            every subject is at risk from the start.
        label : str or None, default None
            Name of the estimate; None keeps the constructor's.
        alpha : float or None, default None
            Band level for this fit; None keeps the constructor's.
        ci_labels : tuple of two str or None, default None
            Names of the lower and upper band, kept as `ci_labels_`.
        weights : array-like of shape (n_samples,) or None, default None
            Positive weight of each subject (for example a count of identical subjects).

        Returns
        -------
        self : KaplanMeierFitter
            The fitted estimator.

        Raises
        ------
        ValueError
            If an input is not finite or has the wrong length, a weight is not positive, an entry time is
            after its duration, or (as lifelines' StatError) the subjects entered by the first half of the event
            table have all left it.
        """
        return _CALL(KM_FIT,
                            (self, durations, event_observed, timeline, entry, label, alpha, ci_labels, weights),
                            _CONTEXT)

    def fit_right_censoring(self, durations, event_observed=None, timeline=None, entry=None, label=None,
                            alpha=None, ci_labels=None, weights=None):
        """Estimate the survival function from right-censored durations (the same as `fit`)."""
        return _CALL(KM_FIT,
                            (self, durations, event_observed, timeline, entry, label, alpha, ci_labels, weights),
                            _CONTEXT)

    def survival_function_at_times(self, times, label=None, *, interpolate=False):
        """Survival probability at the given times.

        Parameters
        ----------
        times : float or array-like of shape (n_times,)
            Times to read. Before the first time of the estimate the probability is 1.
        label : str or None, default None
            lifelines' name for its returned Series; the result here is an Array, which carries no name,
            so the value has no effect.
        interpolate : bool, default False
            False reads the step function; True interpolates linearly between its times.

        Returns
        -------
        survival : float or Array of shape (n_times,), float64
        """
        return _CALL(KM_AT, (self, times, _AT_SURVIVAL, interpolate), _CONTEXT)

    def predict(self, times, interpolate=False):
        """Survival probability at the given times (the same as `survival_function_at_times`)."""
        return _CALL(KM_AT, (self, times, _AT_SURVIVAL, interpolate), _CONTEXT)

    def cumulative_density_at_times(self, times, label=None, *, interpolate=False):
        """One minus the survival probability at the given times.

        Parameters
        ----------
        times : float or array-like of shape (n_times,)
            Times to read.
        label : str or None, default None
            As in :meth:`survival_function_at_times`: no effect on the returned Array.
        interpolate : bool, default False
            False reads the step function; True interpolates linearly.

        Returns
        -------
        density : float or Array of shape (n_times,), float64
        """
        return _CALL(KM_AT, (self, times, _AT_CDF, interpolate), _CONTEXT)

    def percentile(self, p):
        """Time at which the survival function first falls to `p` or below.

        Parameters
        ----------
        p : float or array-like
            Survival probabilities in [0, 1].

        Returns
        -------
        time : float or Array, float64
            ``inf`` where the estimate never reaches the probability.
        """
        return _CALL(KM_AT, (self, p, _AT_PERCENTILE, False), _CONTEXT)

    def at_risk_counts(self, times):
        """Subjects at risk, censored and observed at the given times (the table printed under a survival plot).

        Parameters
        ----------
        times : float or array-like of shape (n_times,)
            Times to read.

        Returns
        -------
        counts : Array of shape (n_times, 3), float64
            Per time: the subjects still at risk just after it, and the censored and observed subjects up to it
            (weighted).
        """
        return _CALL(KM_AT, (self, times, _AT_RISK_COUNTS, False), _CONTEXT)


class StatisticalResult:
    """Result of a log-rank test.

    Attributes
    ----------
    test_statistic : float
        The chi-square statistic.
    p_value : float
        Probability of a statistic at least this large when the groups have the same survival.
    degrees_of_freedom : int
        Number of groups minus one.
    test_name : str
        Name of the test, as lifelines: ``"logrank_test"`` or ``"multivariate_logrank_test"`` with "logrank"
        replaced by the weighting's name (``"Wilcoxon"``, ``"Tarone-Ware"``, ``"Peto"``,
        ``"Flemington-Harrington"``).
    null_distribution : str
        ``"chi squared"``.
    t_0 : float or int
        Truncation time as given (-1 for none).
    weightings : str or None
        Weighting of the test.
    p, q : float
        The Fleming-Harrington exponents (present for that weighting only).
    n_groups : int
        Number of groups compared.
    """


def logrank_test(durations_A, durations_B, event_observed_A=None, event_observed_B=None, t_0=-1, weights_A=None,
                 weights_B=None, weightings=None, p=None, q=None, *, device=None):
    """Log-rank test of whether two groups have the same survival function.

    Follows lifelines' ``statistics.logrank_test``.

    Parameters
    ----------
    durations_A, durations_B : array-like
        Durations of the subjects of each group.
    event_observed_A, event_observed_B : array-like or None, default None
        1 when the event was observed, 0 when censored; None means every event was observed.
    t_0 : float, default -1
        Durations past `t_0` are censored at `t_0`; -1 uses the whole follow-up.
    weights_A, weights_B : array-like or None, default None
        Positive weight of each subject.
    weightings : {None, 'wilcoxon', 'tarone-ware', 'peto', 'fleming-harrington'}, default None
        Weighting of the event times: None is the log-rank test, 'wilcoxon' weights by the number at risk
        (Gehan-Breslow), 'tarone-ware' by its square root, 'peto' by the Peto-Peto survival estimate,
        'fleming-harrington' by ``S(t-)**p * (1 - S(t-))**q`` with ``S(t-)`` the pooled Kaplan-Meier estimate
        just before each time (Fleming and Harrington), and the Peto-Peto weight is
        ``prod over u <= t of (1 - d_u / (n_u + 1))``, the current time included (Klein and Moeschberger). The
        p-value is the float64 chi-square tail.
    p, q : float or None, default None
        Exponents of the Fleming-Harrington weights (required with that weighting).
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs: None on this installation's device, 'gpu' on the GPU (it requires a GPU
        installation), 'cpu' on the CPU. Every device returns the same float64 result.

    Returns
    -------
    result : StatisticalResult
        With `test_statistic`, `p_value` and `degrees_of_freedom` (1).

    Examples
    --------
    >>> import mojolearn
    >>> r = mojolearn.logrank_test([6, 7, 10, 15, 19, 25], [1, 3, 4, 5, 8, 9])
    >>> r.degrees_of_freedom
    1
    """
    return _CALL(LOGRANK_TWO,
                        (StatisticalResult(), durations_A, durations_B, event_observed_A, event_observed_B, t_0,
                         weights_A, weights_B, weightings, p, q, device), _CONTEXT)


def multivariate_logrank_test(event_durations, groups, event_observed=None, weights=None, t_0=-1, weightings=None,
                              p=None, q=None, *, device=None):
    """Log-rank test of whether k groups have the same survival function.

    Follows lifelines' ``statistics.multivariate_logrank_test``.

    Parameters
    ----------
    event_durations : array-like of shape (n_samples,)
        Duration of each subject.
    groups : array-like of shape (n_samples,)
        Group label of each subject (at least two different labels).
    event_observed : array-like of shape (n_samples,) or None, default None
        1 when the event was observed, 0 when censored; None means every event was observed.
    weights : array-like of shape (n_samples,) or None, default None
        Positive weight of each subject.
    t_0 : float, default -1
        Durations past `t_0` are censored at `t_0`; -1 uses the whole follow-up.
    weightings : {None, 'wilcoxon', 'tarone-ware', 'peto', 'fleming-harrington'}, default None
        Weighting of the event times, as in `logrank_test`.
    p, q : float or None, default None
        Exponents of the Fleming-Harrington weights.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs: None on this installation's device, 'gpu' on the GPU (it requires a GPU
        installation), 'cpu' on the CPU. Every device returns the same float64 result.

    Returns
    -------
    result : StatisticalResult
        With `test_statistic`, `p_value` and `degrees_of_freedom` (groups minus one).

    Examples
    --------
    >>> import mojolearn
    >>> r = mojolearn.multivariate_logrank_test([3, 5, 7, 2, 8, 9, 4, 6, 10], [0, 0, 0, 1, 1, 1, 2, 2, 2])
    >>> r.degrees_of_freedom
    2
    """
    return _CALL(LOGRANK,
                        (StatisticalResult(), event_durations, groups, event_observed, weights, t_0, weightings, p, q,
                         device), _CONTEXT)
