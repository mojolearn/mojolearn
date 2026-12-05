# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The survival metrics (lane survival-2, 2026-11-29): concordance indices, the time-dependent AUC and the Brier
scores. Every function is one native call of the survival family's entry (`_survival_door.py`,
bindings/survival_metrics_door.mojo); computation runs on the device or the CPU (float64), with exact pair
counts in O(n log^2 n).
"""
from ._survival_door import (CALL as _CALL, CONTEXT as _CONTEXT, CONCORDANCE, CONCORDANCE_IPCW,
                             CUMULATIVE_DYNAMIC_AUC, BRIER, INTEGRATED_BRIER)

__all__ = ["concordance_index", "concordance_index_censored", "concordance_index_ipcw", "cumulative_dynamic_auc",
           "brier_score", "integrated_brier_score"]

_LIFELINES = 0
_SKSURV = 1


def concordance_index(event_times, predicted_scores, event_observed=None, *, device=None):
    """Harrell's concordance index, as lifelines' ``utils.concordance_index``.

    A pair of subjects is comparable when the earlier time is an observed event, or both times are equal and the
    later subject is censored. A comparable pair is concordant when the subject with the earlier event has the
    lower predicted score (scores are predicted survival times: higher means later); a tie in score counts one
    half.

    Parameters
    ----------
    event_times : array-like of shape (n_samples,)
    predicted_scores : array-like of shape (n_samples,)
        Higher means a longer predicted survival.
    event_observed : array-like of shape (n_samples,) or None, default None
        1 (or True) for an observed event; None means every event was observed.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs: None on this installation's device, 'gpu' on the GPU (it requires a GPU
        installation), 'cpu' on the CPU. Every device returns the same float64 result.

    Returns
    -------
    float
        Concordant pairs plus half the tied pairs, over the comparable pairs.

    Examples
    --------
    >>> import mojolearn
    >>> mojolearn.concordance_index([1, 2, 3, 4], [1, 2, 3, 4])
    1.0
    """
    return _CALL(CONCORDANCE, (_LIFELINES, event_times, predicted_scores, event_observed, 0.0, device), _CONTEXT)


def concordance_index_censored(event_indicator, event_time, estimate, tied_tol=1e-8, *, device=None):
    """Harrell's concordance index, as scikit-survival's ``metrics.concordance_index_censored``.

    `estimate` is a risk (higher means an earlier event). Pairs are comparable as in `concordance_index`; risks
    within `tied_tol` of each other count one half.

    Parameters
    ----------
    event_indicator : array-like of bool of shape (n_samples,)
    event_time : array-like of shape (n_samples,)
    estimate : array-like of shape (n_samples,)
    tied_tol : float, default 1e-8
    device : {None, 'gpu', 'cpu'}, default None
        As in `concordance_index`.

    Returns
    -------
    tuple
        ``(cindex, concordant, discordant, tied_risk, tied_time)``; `tied_time` counts the comparable pairs of an
        event and a censoring at the same time.

    Examples
    --------
    >>> import mojolearn
    >>> mojolearn.concordance_index_censored([True, True, False], [1.0, 2.0, 3.0], [3.0, 2.0, 1.0])[0]
    1.0
    """
    return _CALL(CONCORDANCE, (_SKSURV, event_time, estimate, event_indicator, tied_tol, device), _CONTEXT)


def concordance_index_ipcw(survival_train, survival_test, estimate, tau=None, tied_tol=1e-8, *, device=None):
    """Uno's concordance index with inverse probability of censoring weights, as scikit-survival's
    ``metrics.concordance_index_ipcw``.

    Each comparable pair is weighted by ``1 / G(t_i)**2``, with G the Kaplan-Meier estimate of the censoring
    distribution of `survival_train` (a step that includes a censoring at its time; at each time the censorings
    are divided by the subjects at risk less that time's events); test subjects at or past `tau` get weight 0 as
    the earlier subject. A test event past the largest training time raises ValueError while G is still positive
    there, as scikit-survival.

    Parameters
    ----------
    survival_train, survival_test : tuple (event, time) or structured array
        The event flags and times; a structured array's two fields are read as (event, time).
    estimate : array-like of shape (n_test,)
        A risk (higher means an earlier event).
    tau : float or None, default None
    tied_tol : float, default 1e-8
    device : {None, 'gpu', 'cpu'}, default None
        As in `concordance_index`.

    Returns
    -------
    tuple
        ``(cindex, concordant, discordant, tied_risk, tied_time)``.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> train = (np.array([True, False, True, True, False, True]), np.array([2.0, 3.0, 4.0, 5.0, 6.0, 8.0]))
    >>> test = (np.array([True, True, False, True]), np.array([2.5, 3.5, 4.5, 5.5]))
    >>> cindex = mojolearn.concordance_index_ipcw(train, test, [0.9, 0.6, 0.4, 0.2])[0]
    """
    return _CALL(CONCORDANCE_IPCW, (survival_train, survival_test, estimate, tau, tied_tol, device), _CONTEXT)


def cumulative_dynamic_auc(survival_train, survival_test, estimate, times, tied_tol=1e-8, *, device=None):
    """The cumulative/dynamic AUC, as scikit-survival's ``metrics.cumulative_dynamic_auc``.

    At each time t, the cases are the test subjects with an event at or before t (weighted by ``1 / G(t_i)``) and
    the controls those still at risk after t; the AUC is the weighted share of (case, control) pairs whose case
    has the higher risk, ties counting one half.

    Parameters
    ----------
    survival_train, survival_test : tuple (event, time) or structured array
    estimate : array-like of shape (n_test,) or (n_test, n_times)
        A risk, the same at every time or one column per time.
    times : array-like of shape (n_times,)
        Strictly increasing, inside the test data's follow-up ``[min, max)``.
    tied_tol : float, default 1e-8
    device : {None, 'gpu', 'cpu'}, default None
        As in `concordance_index`.

    Returns
    -------
    auc : Array of shape (n_times,), float64
        NaN at a time with no event at or before it.
    mean_auc : float
        The AUC averaged over the times with the test data's Kaplan-Meier drops as weights (NaN when an AUC is).

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> train = (np.array([True, False, True, True, False, True]), np.array([2.0, 3.0, 4.0, 5.0, 6.0, 8.0]))
    >>> test = (np.array([True, True, False, True]), np.array([2.5, 3.5, 4.5, 5.5]))
    >>> auc, mean_auc = mojolearn.cumulative_dynamic_auc(train, test, [0.9, 0.6, 0.4, 0.2], [3.0, 4.0, 5.0])
    >>> auc.shape
    (3,)
    """
    return _CALL(CUMULATIVE_DYNAMIC_AUC, (survival_train, survival_test, estimate, times, tied_tol, device),
                 _CONTEXT)


def brier_score(survival_train, survival_test, estimate, times, *, device=None):
    """The time-dependent Brier score with censoring weights, as scikit-survival's ``metrics.brier_score``.

    Parameters
    ----------
    survival_train, survival_test : tuple (event, time) or structured array
    estimate : array-like of shape (n_test, n_times)
        Predicted survival probabilities at each time.
    times : array-like of shape (n_times,)
        Strictly increasing, inside the test data's follow-up ``[min, max)``.
    device : {None, 'gpu', 'cpu'}, default None
        As in `concordance_index`.

    Returns
    -------
    times : Array of shape (n_times,), float64
    brier_scores : Array of shape (n_times,), float64

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> train = (np.array([True, False, True, True, False, True]), np.array([2.0, 3.0, 4.0, 5.0, 6.0, 8.0]))
    >>> test = (np.array([True, True, False, True]), np.array([2.5, 3.5, 4.5, 5.5]))
    >>> survival = np.full((4, 3), 0.5)
    >>> times, scores = mojolearn.brier_score(train, test, survival, [3.0, 4.0, 5.0])
    >>> scores.shape
    (3,)
    """
    return _CALL(BRIER, (survival_train, survival_test, estimate, times, device), _CONTEXT)


def integrated_brier_score(survival_train, survival_test, estimate, times, *, device=None):
    """The Brier score integrated over the times (trapezoid rule) and divided by their range, as scikit-survival's
    ``metrics.integrated_brier_score``.

    Parameters
    ----------
    survival_train, survival_test : tuple (event, time) or structured array
    estimate : array-like of shape (n_test, n_times)
    times : array-like of shape (n_times,)
        At least two times.
    device : {None, 'gpu', 'cpu'}, default None
        As in `concordance_index`.

    Returns
    -------
    float

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> train = (np.array([True, False, True, True, False, True]), np.array([2.0, 3.0, 4.0, 5.0, 6.0, 8.0]))
    >>> test = (np.array([True, True, False, True]), np.array([2.5, 3.5, 4.5, 5.5]))
    >>> score = mojolearn.integrated_brier_score(train, test, np.full((4, 3), 0.5), [3.0, 4.0, 5.0])
    """
    return _CALL(INTEGRATED_BRIER, (survival_train, survival_test, estimate, times, device), _CONTEXT)
