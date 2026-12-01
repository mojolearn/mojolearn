# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Conformal prediction: prediction intervals and prediction sets with a finite-sample coverage guarantee.

The array functions take predictions and targets as arrays, so they work with any estimator's output. The
estimator wrappers (`SplitConformalRegressor`, `SplitConformalClassifier`, `CrossConformalRegressor`,
`ConformalizedQuantileRegressor`) follow MAPIE's names and methods and fit and query a mojolearn estimator natively. Every function is one native call; the computation runs on the GPU or the CPU (``device=``) in float64,
with every rank and tie decided by a fixed rule, so the same inputs give the same bits on every machine and device.
"""
from ._conformal_door import (CALL as _CALL, CONTEXT as _CONTEXT, SPLIT_INTERVAL, SPLIT_SET, REG_COVERAGE,
                              REG_WIDTH, CLASS_COVERAGE, CLASS_WIDTH, FOLDS, CROSS_INTERVAL,
                              CQR_INTERVAL, ACI_INTERVAL)

__all__ = ["split_conformal_interval", "split_conformal_set", "regression_coverage_score",
           "regression_mean_width_score", "classification_coverage_score", "classification_mean_width_score",
           "conformal_folds", "cross_conformal_interval", "conformalized_quantile_interval",
           "adaptive_conformal_interval",
           "SplitConformalRegressor", "SplitConformalClassifier", "CrossConformalRegressor",
           "ConformalizedQuantileRegressor"]

#: name -> the module that defines it (the estimator wrappers connect the native estimator entry at their import)
_LAZY = dict.fromkeys(("SplitConformalRegressor", "SplitConformalClassifier", "CrossConformalRegressor",
                       "ConformalizedQuantileRegressor"), "_conformal_estimators")


def __getattr__(name):
    # glue: once per name, at its first read: import the one module that defines it
    where = _LAZY.get(name)
    if where is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module
    value = getattr(import_module(f"{__package__}.{where}"), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(_LAZY))  # glue: module attribute names for dir


def split_conformal_interval(y_pred, y_conformalize, y_pred_conformalize, *, confidence_level=0.9,
                             conformity_score="absolute", sigma=None, sigma_conformalize=None,
                             allow_infinite_bounds=False, device=None):
    """Split conformal prediction intervals for regression.

    The conformity scores of the conformalization rows are their absolute residuals (or the residuals divided by
    a per-row scale). At confidence level ``c`` over ``m`` rows the interval half-width is the ``k``-th smallest
    score with ``k = ceil((m + 1) c)``, which covers a new exchangeable row with probability at least ``c``.

    Parameters
    ----------
    y_pred : array-like of shape (n_samples,)
        Point predictions of the rows to bound.
    y_conformalize : array-like of shape (n_conformalize,)
        True targets of the conformalization rows (rows the model did not train on).
    y_pred_conformalize : array-like of shape (n_conformalize,)
        The model's predictions of the conformalization rows.
    confidence_level : float or array-like of floats, default 0.9
        Target coverage, each strictly between 0 and 1. Several levels give several intervals.
    conformity_score : {"absolute", "residual_normalized"}, default "absolute"
        ``"absolute"``: ``|y - y_pred|``. ``"residual_normalized"``: ``|y - y_pred| / sigma``; the interval is then
        ``y_pred -/+ q * sigma``.
    sigma, sigma_conformalize : array-like of shape (n_samples,) and (n_conformalize,), default None
        Positive scale of each row (for example a model of the absolute residual); required by
        ``"residual_normalized"`` and refused otherwise.
    allow_infinite_bounds : bool, default False
        When a level asks for more coverage than ``m`` rows can certify (``k > m``), True returns infinite bounds;
        False uses the largest score.
    device : {None, "gpu", "cpu"}, default None
        Where the computation runs: None on this installation's device (the GPU when there is one), ``"gpu"`` on
        the GPU, ``"cpu"`` on the CPU. Every device gives the same bits.

    Returns
    -------
    Array of shape (n_samples, 2, n_confidence_levels), float64
        ``[:, 0, :]`` the lower and ``[:, 1, :]`` the upper bounds.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import conformal
    >>> bounds = conformal.split_conformal_interval([10.0], [1.0, 2.0, 3.0, 4.0], [1.5, 2.0, 2.0, 5.0],
    ...                                             confidence_level=0.5)
    >>> np.asarray(bounds)[0, :, 0].tolist()
    [9.0, 11.0]
    """
    return _CALL(SPLIT_INTERVAL, (y_pred, y_conformalize, y_pred_conformalize, confidence_level, conformity_score,
                                  sigma, sigma_conformalize, allow_infinite_bounds, device), _CONTEXT)


def split_conformal_set(y_pred_proba, y_conformalize, y_pred_proba_conformalize, *, confidence_level=0.9,
                        conformity_score="lac", include_last_label=True, k_reg=None, lambda_reg=0.01,
                        random_state=None, device=None):
    """Split conformal prediction sets for classification.

    Parameters
    ----------
    y_pred_proba : array-like of shape (n_samples, n_classes)
        Class probabilities of the rows to classify.
    y_conformalize : array-like of shape (n_conformalize,)
        True classes of the conformalization rows, as column indices ``0 .. n_classes - 1``.
    y_pred_proba_conformalize : array-like of shape (n_conformalize, n_classes)
        Class probabilities of the conformalization rows.
    confidence_level : float or array-like of floats, default 0.9
        Target coverage, each strictly between 0 and 1.
    conformity_score : {"lac", "aps", "raps"}, default "lac"
        ``"lac"``: one minus the true class's probability; a class is in the set when one minus its probability is
        at most the quantile. ``"aps"``: the cumulative probability of the classes ranked at or above the true
        class (highest probability first, ties by column index). ``"raps"``: APS plus the penalty
        ``lambda_reg * max(0, rank - k_reg)``.
    include_last_label : bool or "randomized", default True
        APS and RAPS: True adds classes in rank order up to and including the one whose cumulative score reaches
        the quantile; False keeps only classes whose cumulative score is at most the quantile; ``"randomized"``
        drops that last class at random so that coverage is exact (the conformalization scores are randomized the
        same way).
    k_reg : int or None, default None
        RAPS: the rank after which the penalty applies. None estimates it per level as the conformal quantile of
        the true classes' ranks on the conformalization rows.
    lambda_reg : float, default 0.01
        RAPS: the penalty per rank past ``k_reg``.
    random_state : int or None, default None
        Seed of the uniform draws of ``include_last_label="randomized"`` (one draw per row, a counter-based stream);
        None draws a seed from the operating system.
    device : {None, "gpu", "cpu"}, default None
        Where the computation runs: None on this installation's device (the GPU when there is one), ``"gpu"`` on
        the GPU, ``"cpu"`` on the CPU. Every device gives the same bits.

    Returns
    -------
    Array of shape (n_samples, n_classes, n_confidence_levels), uint8
        1 where the class is in the row's set at that level, else 0 (use ``.astype(bool)`` for a mask).

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import conformal
    >>> sets = conformal.split_conformal_set([[0.65, 0.35]], [0, 1, 1], [[0.7, 0.3], [0.4, 0.6], [0.8, 0.2]],
    ...                                      confidence_level=0.5)
    >>> np.asarray(sets)[0, :, 0].tolist()
    [1, 0]
    """
    return _CALL(SPLIT_SET, (y_pred_proba, y_conformalize, y_pred_proba_conformalize, confidence_level,
                             conformity_score, include_last_label, k_reg, lambda_reg, random_state, device), _CONTEXT)


def regression_coverage_score(y_true, y_intervals, *, device=None):
    """Share of rows whose target lies inside its interval, per confidence level (MAPIE's metric).

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
    y_intervals : array of shape (n_samples, 2) or (n_samples, 2, n_confidence_levels), float64
        Lower and upper bounds, as `split_conformal_interval` returns them (C-contiguous float64).

    device : {None, "gpu", "cpu"}, default None
        Where the computation runs: None on this installation's device (the GPU when there is one), ``"gpu"`` on
        the GPU, ``"cpu"`` on the CPU. Every device gives the same bits.

    Returns
    -------
    Array of shape (n_confidence_levels,), float64

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import conformal
    >>> np.asarray(conformal.regression_coverage_score([1.0, 5.0], np.array([[0.0, 2.0], [0.0, 2.0]]))).tolist()
    [0.5]
    """
    return _CALL(REG_COVERAGE, (y_true, y_intervals, device), _CONTEXT)


def regression_mean_width_score(y_intervals, *, device=None):
    """Mean interval width (upper minus lower bound), per confidence level (MAPIE's metric).

    Parameters
    ----------
    y_intervals : array of shape (n_samples, 2) or (n_samples, 2, n_confidence_levels), float64

    device : {None, "gpu", "cpu"}, default None
        Where the computation runs: None on this installation's device (the GPU when there is one), ``"gpu"`` on
        the GPU, ``"cpu"`` on the CPU. Every device gives the same bits.

    Returns
    -------
    Array of shape (n_confidence_levels,), float64

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import conformal
    >>> np.asarray(conformal.regression_mean_width_score(np.array([[0.0, 2.0], [1.0, 2.0]]))).tolist()
    [1.5]
    """
    return _CALL(REG_WIDTH, (y_intervals, device), _CONTEXT)


def classification_coverage_score(y_true, y_pred_set, *, device=None):
    """Share of rows whose true class is in its prediction set, per confidence level (MAPIE's metric).

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        True classes as column indices of the sets.
    y_pred_set : array of shape (n_samples, n_classes) or (n_samples, n_classes, n_confidence_levels)
        Sets as `split_conformal_set` returns them (uint8 or bool, C-contiguous).

    device : {None, "gpu", "cpu"}, default None
        Where the computation runs: None on this installation's device (the GPU when there is one), ``"gpu"`` on
        the GPU, ``"cpu"`` on the CPU. Every device gives the same bits.

    Returns
    -------
    Array of shape (n_confidence_levels,), float64

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import conformal
    >>> sets = np.array([[1, 0], [1, 0]], dtype=np.uint8)
    >>> np.asarray(conformal.classification_coverage_score([0, 1], sets)).tolist()
    [0.5]
    """
    return _CALL(CLASS_COVERAGE, (y_true, y_pred_set, device), _CONTEXT)


def classification_mean_width_score(y_pred_set, *, device=None):
    """Mean prediction-set size, per confidence level (MAPIE's metric).

    Parameters
    ----------
    y_pred_set : array of shape (n_samples, n_classes) or (n_samples, n_classes, n_confidence_levels)

    device : {None, "gpu", "cpu"}, default None
        Where the computation runs: None on this installation's device (the GPU when there is one), ``"gpu"`` on
        the GPU, ``"cpu"`` on the CPU. Every device gives the same bits.

    Returns
    -------
    Array of shape (n_confidence_levels,), float64

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import conformal
    >>> sets = np.array([[1, 1], [1, 0]], dtype=np.uint8)
    >>> np.asarray(conformal.classification_mean_width_score(sets)).tolist()
    [1.5]
    """
    return _CALL(CLASS_WIDTH, (y_pred_set, device), _CONTEXT)


def conformal_folds(n_samples, n_splits=5, *, random_state=None, device=None):
    """The fold of every row for cross-conformal prediction.

    Rows are shuffled by a counter-based random stream (each row's position is a pure function of the seed and its
    index) and cut into ``n_splits`` consecutive runs, the first ``n_samples % n_splits`` one row longer, as
    scikit-learn's ``KFold(shuffle=True)`` sizes them.

    Parameters
    ----------
    n_samples : int
    n_splits : int, default 5
        Between 2 and ``n_samples``; -1 (or ``n_samples``) is leave-one-out: row ``i`` is fold ``i``.
    random_state : int or None, default None
        Seed of the shuffle; None draws one from the operating system.
    device : {None, "gpu", "cpu"}, default None
        Where the computation runs: None on this installation's device (the GPU when there is one), ``"gpu"`` on
        the GPU, ``"cpu"`` on the CPU. Every device gives the same bits.

    Returns
    -------
    Array of shape (n_samples,), int32

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import conformal
    >>> folds = np.asarray(conformal.conformal_folds(10, 3, random_state=0))
    >>> sorted(np.bincount(folds).tolist())
    [3, 3, 4]
    """
    return _CALL(FOLDS, (n_samples, n_splits, random_state, device), _CONTEXT)


def cross_conformal_interval(y_true, y_pred_oof, folds, y_pred_folds, *, y_pred=None, confidence_level=0.9,
                             method="plus", allow_infinite_bounds=False, device=None):
    """Cross-conformal (CV+, jackknife+) prediction intervals from out-of-fold predictions.

    Each training row ``i`` was predicted by the model of the fold that left it out, with residual
    ``R_i = |y_i - y_pred_oof_i|``. At confidence level ``c`` over ``n`` rows, with ``k = ceil((n + 1) c)``:

    - ``"plus"`` (CV+, or jackknife+ with leave-one-out folds): the lower bound of a new row is the
      ``(n + 1 - k)``-th smallest of ``mu_{-f_i}(x) - R_i`` and the upper bound the ``k``-th smallest of
      ``mu_{-f_i}(x) + R_i``, where ``mu_{-f}`` is the model fitted without fold ``f``.
    - ``"minmax"``: ``[min_f mu_{-f}(x) - Q, max_f mu_{-f}(x) + Q]`` with ``Q`` the ``k``-th smallest residual.
    - ``"base"``: ``y_pred -/+ Q``, ``y_pred`` the prediction of a model fitted on every row.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
    y_pred_oof : array-like of shape (n_samples,)
        Out-of-fold predictions of the training rows.
    folds : array-like of shape (n_samples,)
        The fold of each training row, ``0 .. n_splits - 1`` (for example from `conformal_folds`).
    y_pred_folds : array-like of shape (n_splits, n_test)
        Row ``f``: the predictions of the new rows by the model fitted without fold ``f``.
    y_pred : array-like of shape (n_test,) or None, default None
        Required by ``method="base"``.
    confidence_level : float or array-like of floats, default 0.9
    method : {"plus", "minmax", "base"}, default "plus"
    allow_infinite_bounds : bool, default False
        When a level needs more rows than were given, True returns infinite bounds; False the extreme value.
    device : {None, "gpu", "cpu"}, default None
        Where the computation runs: None on this installation's device (the GPU when there is one), ``"gpu"`` on
        the GPU, ``"cpu"`` on the CPU. Every device gives the same bits.

    Returns
    -------
    Array of shape (n_test, 2, n_confidence_levels), float64

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import conformal
    >>> iv = conformal.cross_conformal_interval([1.0, 2.0, 3.0, 4.0], [1.5, 2.0, 2.0, 5.0], [0, 0, 1, 1],
    ...                                         [[10.0], [12.0]], confidence_level=0.5)
    >>> np.asarray(iv)[0, :, 0].tolist()
    [10.0, 13.0]
    """
    return _CALL(CROSS_INTERVAL, (y_true, y_pred_oof, folds, y_pred_folds, y_pred, confidence_level, method,
                                  allow_infinite_bounds, device), _CONTEXT)


def conformalized_quantile_interval(y_pred_low, y_pred_high, y_conformalize, y_pred_low_conformalize,
                                    y_pred_high_conformalize, *, confidence_level=0.9, symmetric_correction=False,
                                    allow_infinite_bounds=False, device=None):
    """Conformalized quantile regression (CQR) intervals from a lower and an upper quantile model's predictions.

    The models' band ``[lo(x), hi(x)]`` (their levels are usually ``(1 - c) / 2`` and ``(1 + c) / 2``) is widened or
    narrowed by the conformalization rows' scores so that it covers a new exchangeable row with probability at
    least ``c``.

    Parameters
    ----------
    y_pred_low, y_pred_high : array-like of shape (n_samples,)
        The quantile models' predictions of the rows to bound.
    y_conformalize : array-like of shape (n_conformalize,)
    y_pred_low_conformalize, y_pred_high_conformalize : array-like of shape (n_conformalize,)
    confidence_level : float, default 0.9
        One level, strictly between 0 and 1 (the quantile models are fitted for it).
    symmetric_correction : bool, default False
        True: one correction ``Q``, the ``ceil((m + 1) c)``-th smallest of ``max(lo - y, y - hi)``, on both ends.
        False: each end its own correction, from ``lo - y`` and ``y - hi`` at the one-tail rank
        ``ceil((m + 1)(1 + c) / 2)``.
    allow_infinite_bounds : bool, default False
        When the level needs more rows than were given, True returns infinite bounds; False the largest score.
    device : {None, "gpu", "cpu"}, default None
        Where the computation runs: None on this installation's device (the GPU when there is one), ``"gpu"`` on
        the GPU, ``"cpu"`` on the CPU. Every device gives the same bits.

    Returns
    -------
    Array of shape (n_samples, 2, 1), float64

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import conformal
    >>> iv = conformal.conformalized_quantile_interval([0.0], [2.0], [1.0, 3.0, -1.0, 1.0], [0.0] * 4, [2.0] * 4,
    ...                                                confidence_level=0.5, symmetric_correction=True)
    >>> np.asarray(iv)[0, :, 0].tolist()
    [-1.0, 3.0]
    """
    return _CALL(CQR_INTERVAL, (y_pred_low, y_pred_high, y_conformalize, y_pred_low_conformalize,
                                y_pred_high_conformalize, confidence_level, symmetric_correction, allow_infinite_bounds,
                                device), _CONTEXT)


def adaptive_conformal_interval(y_true, y_pred, *, confidence_level=0.9, gamma=0.005, window=None, device=None):
    """Adaptive conformal inference (ACI) for a time series of predictions.

    Step ``t``'s interval is ``y_pred[t] -/+ Q_t``, ``Q_t`` the conformal quantile at confidence ``1 - alpha_t`` of
    the absolute residuals of the earlier steps (all of them, or the last ``window``). After step ``t`` the
    miscoverage level moves toward the target: ``alpha_{t+1} = alpha_t + gamma * (alpha - err_t)``, with
    ``alpha = 1 - confidence_level`` and ``err_t = 1`` when ``y_true[t]`` fell outside its interval. The long-run
    miss rate then approaches ``alpha`` even when the data drift.

    Parameters
    ----------
    y_true : array-like of shape (n_steps,)
        The observed series, in time order.
    y_pred : array-like of shape (n_steps,)
        The forecast of each step, made before it was observed.
    confidence_level : float, default 0.9
        The target coverage, strictly between 0 and 1.
    gamma : float, default 0.005
        The step size of the level's update (0 keeps it fixed: plain online split conformal).
    window : int or None, default None
        How many earlier steps' residuals each step ranks; None ranks every earlier step.
    device : {None, "gpu", "cpu"}, default None
        Where the computation runs: None on this installation's device (the GPU when there is one), ``"gpu"`` on
        the GPU, ``"cpu"`` on the CPU. Every device gives the same bits.

    Returns
    -------
    y_pred_intervals : Array of shape (n_steps, 2, 1), float64
        The first step (no history) has infinite bounds; a step whose level ``alpha_t`` reached 1 has the empty
        interval (lower bound ``+inf``, upper bound ``-inf``).
    alpha : Array of shape (n_steps,), float64
        The miscoverage level each step used.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import conformal
    >>> iv, alpha = conformal.adaptive_conformal_interval([1.0, 2.0, 0.5, 3.0], [0.0] * 4, confidence_level=0.5,
    ...                                                   gamma=0.1)
    >>> np.asarray(iv)[1:, :, 0].tolist()
    [[-1.0, 1.0], [-2.0, 2.0], [-1.0, 1.0]]
    """
    return _CALL(ACI_INTERVAL, (y_true, y_pred, confidence_level, gamma, window, device), _CONTEXT)
