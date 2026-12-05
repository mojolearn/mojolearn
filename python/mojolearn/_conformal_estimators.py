# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The conformal estimator wrappers (lane nf-conformal, 2026-12-01): MAPIE's classes over a mojolearn estimator.

Every method is one native call of the conformal family's entry (`_conformal_door.py`,
bindings/conformal_estimator_door.mojo). The wrapped estimator is cloned, fitted and queried through the
model-selection owner's compiled estimator entry, never through its Python methods: this module connects that entry,
its plan table and MAPIE's default estimators into the family's context once, at its import (so the array functions
of `mojolearn.conformal` never load model selection or the linear family).
"""
from ._conformal_door import (CALL as _CALL, CONTEXT as _CONTEXT, SCR_FIT, SCR_CONFORMALIZE, SCR_PREDICT_INTERVAL,
                              SCR_PREDICT, SCC_FIT, SCC_CONFORMALIZE, SCC_PREDICT_SET, SCC_PREDICT,
                              CCR_FIT_CONFORMALIZE, CCR_PREDICT_INTERVAL, CCR_PREDICT, CQR_FIT, CQR_CONFORMALIZE,
                              CQR_PREDICT_INTERVAL, CQR_PREDICT)

__all__ = ["SplitConformalRegressor", "SplitConformalClassifier", "CrossConformalRegressor",
           "ConformalizedQuantileRegressor"]


def _connect():
    # glue: the native estimator entry, its plan table and MAPIE's defaults (prototypes the door clones natively;
    # never fitted themselves), once, in the estimator hub's pass after every constructor is connected
    # (`_families.after_constructors`, as the trees' and causal defaults are). Built at this module's import, the
    # defaults ran before the linear family's owner was connected (LogisticRegression() raised
    # ValueError 'lr_constructor_parameters', so `mojolearn.conformal` and `python -m mojolearn` failed, 0.9.1 build).
    if "conformal_default_classifier" in _CONTEXT:
        return
    from .model_selection import _NATIVE, _NATIVE_CONTEXT
    from . import LinearRegression, LogisticRegression, QuantileRegressor
    _CONTEXT.update(native_estimator_entry=_NATIVE, native_estimator_context=_NATIVE_CONTEXT,
                    conformal_default_regressor=LinearRegression(),
                    conformal_default_classifier=LogisticRegression(),
                    conformal_default_quantile=QuantileRegressor(alpha=0.0))


from ._families import after_constructors as _after_constructors  # noqa: E402
from . import model_selection as _model_selection, linear_model as _linear_model  # noqa: E402,F401  (load the hub's families)
_after_constructors(_connect)
del _after_constructors

from ._mode import CheckMixin as _CheckMixin  # noqa: E402
from . import _digest_fields  # noqa: E402

# DIGESTS (lane cov-nf-c, 2026-12-01). Each wrapper takes `digest_` and `training_digest_` from the shared base
# (`_mode.CheckMixin`): one native call that hashes, in Mojo, the public fitted attributes (`estimator_` and
# `estimators_` contribute their own digests, `conformity_scores_`, `folds_`) plus the private fields and parameters
# entered below, so a user conformalizes on two devices with their own data and compares two strings. Listed: what
# `conformalize` / `fit_conformalize` write and `predict_interval` / `predict_set` read
# (bindings/conformal_estimator_door.mojo): the sorted scores, the levels, the classifier's thresholds, set sizes and
# seed, and the parameters those methods read at the call (the classifier's score and lambda, the cross method).
# Rows entered once, at this module's import, before the classes; nothing runs at fit.
_digest_fields.rows(
    EXTRA_BY_NAME={
        "SplitConformalRegressor": ("_conformal_sorted", "_conformal_levels"),
        "SplitConformalClassifier": ("_conformal_q", "_conformal_q_randomized", "_conformal_k_reg",
                                     "_conformal_seed", "_conformal_levels"),
        "CrossConformalRegressor": ("_conformal_sorted", "_conformal_levels"),
        "ConformalizedQuantileRegressor": ("_conformal_sorted_low", "_conformal_sorted_high", "_conformal_sorted",
                                           "_conformal_levels"),
    },
    PARAMS_BY_NAME={
        "SplitConformalClassifier": ("conformity_score", "lambda_reg"),
        "CrossConformalRegressor": ("method",),
    },
)


class SplitConformalRegressor(_CheckMixin):
    """Prediction intervals from a regressor and a held-out conformalization set (MAPIE's class).

    ``fit`` trains a clone of the estimator (unless ``prefit=True``), ``conformalize`` computes the absolute
    residuals of the conformalization rows, and ``predict_interval`` returns the point predictions with intervals
    of half-width the ``ceil((m + 1) c)``-th smallest residual, which cover a new exchangeable row with probability
    at least ``c``.

    Parameters
    ----------
    estimator : mojolearn regressor or None, default None
        None uses ``mojolearn.LinearRegression()``. With ``prefit=True`` it must already be fitted.
    confidence_level : float or list of floats, default 0.9
        Target coverage, each strictly between 0 and 1.
    conformity_score : {"absolute"}, default "absolute"
        ``"residual_normalized"`` is accepted by name and refused (it needs a scale per row; use
        `split_conformal_interval` with ``sigma``).
    prefit : bool, default True
        True: the estimator is already fitted and ``fit`` is not called.
    n_jobs, verbose : accepted for MAPIE compatibility
        The estimator's own settings decide its parallelism; the conformal step uses every core.
    random_state : int or None, default None
        Accepted for MAPIE compatibility (the split method draws nothing).
    device : {None, "gpu", "cpu"}, default None
        Where the conformal step runs: None on this installation's device (the GPU when there is one),
        ``"gpu"`` on the GPU, ``"cpu"`` on the CPU; the same bits on every device. The estimator runs where its own ``device`` says.

    Attributes
    ----------
    estimator_ : the fitted estimator
    conformity_scores_ : Array of shape (n_conformalize,), float64

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> from mojolearn.conformal import SplitConformalRegressor
    >>> X = np.arange(40, dtype=np.float64).reshape(20, 2); y = X[:, 0] + 0.5 * X[:, 1]
    >>> scr = SplitConformalRegressor(mojolearn.LinearRegression(), confidence_level=0.8, prefit=False)
    >>> scr = scr.fit(X[:10], y[:10]).conformalize(X[10:], y[10:])
    >>> y_pred, intervals = scr.predict_interval(X[:3])
    >>> np.asarray(intervals).shape
    (3, 2, 1)
    """

    # py-out-owed: bindings/conformal_estimator_door.mojo:78 the wrapped estimator runs through its public door (est_call)
    def __init__(self, estimator=None, confidence_level=0.9, conformity_score="absolute", prefit=True, n_jobs=None,
                 verbose=0, random_state=None, *, device=None):
        self.estimator = estimator
        self.confidence_level = confidence_level
        self.conformity_score = conformity_score
        self.prefit = prefit
        self.n_jobs = n_jobs
        self.verbose = verbose
        self.random_state = random_state
        self.device = device

    def fit(self, X_train, y_train, fit_params=None):
        """Fit a clone of the estimator on the training rows (only with ``prefit=False``).

        Parameters
        ----------
        X_train : array-like of shape (n_samples, n_features)
        y_train : array-like of shape (n_samples,)
        fit_params : dict or None, default None
            Keyword arguments of the estimator's ``fit``.

        Returns
        -------
        self : SplitConformalRegressor
        """
        return _CALL(SCR_FIT, (self, X_train, y_train, fit_params), _CONTEXT)

    def conformalize(self, X_conformalize, y_conformalize, predict_params=None):
        """Compute the conformity scores of rows the estimator did not train on.

        Parameters
        ----------
        X_conformalize : array-like of shape (n_conformalize, n_features)
        y_conformalize : array-like of shape (n_conformalize,)
        predict_params : dict or None, default None
            Keyword arguments of the estimator's ``predict``.

        Returns
        -------
        self : SplitConformalRegressor
        """
        return _CALL(SCR_CONFORMALIZE, (self, X_conformalize, y_conformalize, predict_params), _CONTEXT)

    def predict_interval(self, X, minimize_interval_width=False, allow_infinite_bounds=False):
        """Point predictions and prediction intervals.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        minimize_interval_width : bool, default False
            Has no effect for the absolute score, whose interval is symmetric and already the narrowest.
        allow_infinite_bounds : bool, default False
            When a level needs more conformalization rows than were given, True returns infinite bounds and False
            the largest score.

        Returns
        -------
        y_pred : the estimator's predictions
        y_pred_intervals : Array of shape (n_samples, 2, n_confidence_levels), float64
        """
        return _CALL(SCR_PREDICT_INTERVAL, (self, X, minimize_interval_width, allow_infinite_bounds), _CONTEXT)

    def predict(self, X):
        """The fitted estimator's point predictions.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)

        Returns
        -------
        y_pred : the estimator's predictions
        """
        return _CALL(SCR_PREDICT, (self, X), _CONTEXT)


class SplitConformalClassifier(_CheckMixin):
    """Prediction sets from a classifier and a held-out conformalization set (MAPIE's class).

    Parameters
    ----------
    estimator : mojolearn classifier or None, default None
        None uses ``mojolearn.LogisticRegression()``. Its ``classes_`` must be numeric. With ``prefit=True`` it
        must already be fitted.
    confidence_level : float or list of floats, default 0.9
        Target coverage, each strictly between 0 and 1.
    conformity_score : {"lac", "aps", "raps"}, default "lac"
        As in `split_conformal_set`.
    prefit : bool, default True
        True: the estimator is already fitted and ``fit`` is not called.
    n_jobs, verbose : accepted for MAPIE compatibility
        The estimator's own settings decide its parallelism; the conformal step uses every core.
    random_state : int or None, default None
        Seed of the uniform draws of ``include_last_label="randomized"`` (APS, RAPS).
    k_reg : int or None, default None
        RAPS: the rank after which the penalty applies; None estimates it per level.
    lambda_reg : float, default 0.01
        RAPS: the penalty per rank past ``k_reg``.
    device : {None, "gpu", "cpu"}, default None
        Where the conformal step runs: None on this installation's device (the GPU when there is one),
        ``"gpu"`` on the GPU, ``"cpu"`` on the CPU; the same bits on every device. The estimator runs where its own ``device`` says.

    Attributes
    ----------
    estimator_ : the fitted estimator
    conformity_scores_ : Array of float64, shape (n_conformalize,) (or (n_confidence_levels, n_conformalize) for
        RAPS with a ``k_reg`` estimated per level)

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> from mojolearn.conformal import SplitConformalClassifier
    >>> X = np.arange(80, dtype=np.float64).reshape(40, 2); y = (X[:, 0] > 40).astype(np.float64)
    >>> scc = SplitConformalClassifier(mojolearn.LogisticRegression(), confidence_level=0.8, prefit=False)
    >>> scc = scc.fit(X[::2], y[::2]).conformalize(X[1::2], y[1::2])
    >>> y_pred, sets = scc.predict_set(X[:3])
    >>> np.asarray(sets).shape
    (3, 2, 1)
    """

    # py-out-owed: bindings/conformal_estimator_door.mojo:78 the wrapped estimator runs through its public door (est_call)
    def __init__(self, estimator=None, confidence_level=0.9, conformity_score="lac", prefit=True, n_jobs=None,
                 verbose=0, random_state=None, *, k_reg=None, lambda_reg=0.01, device=None):
        self.estimator = estimator
        self.confidence_level = confidence_level
        self.conformity_score = conformity_score
        self.prefit = prefit
        self.n_jobs = n_jobs
        self.verbose = verbose
        self.random_state = random_state
        self.k_reg = k_reg
        self.lambda_reg = lambda_reg
        self.device = device

    def fit(self, X_train, y_train, fit_params=None):
        """Fit a clone of the estimator on the training rows (only with ``prefit=False``).

        Parameters
        ----------
        X_train : array-like of shape (n_samples, n_features)
        y_train : array-like of shape (n_samples,)
        fit_params : dict or None, default None
            Keyword arguments of the estimator's ``fit``.

        Returns
        -------
        self : SplitConformalClassifier
        """
        return _CALL(SCC_FIT, (self, X_train, y_train, fit_params), _CONTEXT)

    def conformalize(self, X_conformalize, y_conformalize, predict_params=None):
        """Compute the conformity scores and quantiles of rows the estimator did not train on.

        Parameters
        ----------
        X_conformalize : array-like of shape (n_conformalize, n_features)
        y_conformalize : array-like of shape (n_conformalize,)
            True labels (values of the estimator's ``classes_``).
        predict_params : dict or None, default None
            Keyword arguments of the estimator's ``predict_proba``.

        Returns
        -------
        self : SplitConformalClassifier
        """
        return _CALL(SCC_CONFORMALIZE, (self, X_conformalize, y_conformalize, predict_params), _CONTEXT)

    def predict_set(self, X, conformity_score_params=None):
        """Point predictions and prediction sets.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        conformity_score_params : dict or None, default None
            ``{"include_last_label": True | False | "randomized"}`` for APS and RAPS (default True).

        Returns
        -------
        y_pred : the estimator's predictions
        y_pred_set : Array of shape (n_samples, n_classes, n_confidence_levels), uint8 (1: the class is in the set)
        """
        return _CALL(SCC_PREDICT_SET, (self, X, conformity_score_params), _CONTEXT)

    def predict(self, X):
        """The fitted estimator's predictions.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)

        Returns
        -------
        y_pred : the estimator's predictions
        """
        return _CALL(SCC_PREDICT, (self, X), _CONTEXT)


class CrossConformalRegressor(_CheckMixin):
    """Cross-conformal prediction intervals (CV+, jackknife+, minmax, base) over a regressor (MAPIE's class).

    ``fit_conformalize`` fits one clone of the estimator per fold on the other folds' rows, predicts each fold's
    rows with the model that left them out, and fits one more clone on every row. ``predict_interval`` combines the
    fold models' predictions with the out-of-fold residuals (see `cross_conformal_interval`).

    Parameters
    ----------
    estimator : mojolearn regressor or None, default None
        None uses ``mojolearn.LinearRegression()``.
    confidence_level : float or list of floats, default 0.9
        Target coverage, each strictly between 0 and 1.
    conformity_score : {"absolute"}, default "absolute"
    method : {"plus", "minmax", "base"}, default "plus"
    cv : int, default 5
        The number of folds (at least 2), or -1 for leave-one-out (jackknife+). The rows are shuffled by a
        counter-based stream seeded by ``random_state`` (see `conformal_folds`); other splitters are refused.
    n_jobs, verbose : accepted for MAPIE compatibility
        The fold models are fitted one after another, each across every core.
    random_state : int or None, default None
        Seed of the fold shuffle.
    device : {None, "gpu", "cpu"}, default None
        Where the conformal step runs: None on this installation's device (the GPU when there is one),
        ``"gpu"`` on the GPU, ``"cpu"`` on the CPU; the same bits on every device. The estimator runs where its own ``device`` says.

    Attributes
    ----------
    estimators_ : list of the fold models
    estimator_ : the model fitted on every row
    folds_ : Array of shape (n_samples,), int32
    conformity_scores_ : Array of shape (n_samples,), float64 (the out-of-fold absolute residuals)

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> from mojolearn.conformal import CrossConformalRegressor
    >>> X = np.arange(60, dtype=np.float64).reshape(30, 2); y = X[:, 0] - 0.5 * X[:, 1]
    >>> ccr = CrossConformalRegressor(mojolearn.LinearRegression(), confidence_level=0.8, cv=3, random_state=0)
    >>> y_pred, intervals = ccr.fit_conformalize(X, y).predict_interval(X[:2])
    >>> np.asarray(intervals).shape
    (2, 2, 1)
    """

    # py-out-owed: bindings/conformal_estimator_door.mojo:515 per-fold rows and fits through Python objects (est_call)
    def __init__(self, estimator=None, confidence_level=0.9, conformity_score="absolute", method="plus", cv=5,
                 n_jobs=None, verbose=0, random_state=None, *, device=None):
        self.estimator = estimator
        self.confidence_level = confidence_level
        self.conformity_score = conformity_score
        self.method = method
        self.cv = cv
        self.n_jobs = n_jobs
        self.verbose = verbose
        self.random_state = random_state
        self.device = device

    def fit_conformalize(self, X, y, groups=None, fit_params=None, predict_params=None):
        """Fit the fold models and the full model, and compute the out-of-fold residuals.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        y : array-like of shape (n_samples,)
        groups : None
            Group folds are not offered (ValueError); compute the fold models yourself and use
            `cross_conformal_interval`.
        fit_params, predict_params : dict or None, default None
            Keyword arguments of the estimator's ``fit`` and ``predict``.

        Returns
        -------
        self : CrossConformalRegressor
        """
        return _CALL(CCR_FIT_CONFORMALIZE, (self, X, y, groups, fit_params, predict_params), _CONTEXT)

    def predict_interval(self, X, aggregate_predictions="mean", minimize_interval_width=False,
                         allow_infinite_bounds=False):
        """Point predictions and prediction intervals.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        aggregate_predictions : {"mean", "median"} or None, default "mean"
            How the fold models' predictions make the point prediction; None uses the model fitted on every row.
        minimize_interval_width : bool, default False
            Has no effect for the absolute score.
        allow_infinite_bounds : bool, default False
            When a level needs more rows than were given, True returns infinite bounds; False the extreme value.

        Returns
        -------
        y_pred : Array of shape (n_samples,), float64 (the estimator's own output when ``aggregate_predictions`` is
            None)
        y_pred_intervals : Array of shape (n_samples, 2, n_confidence_levels), float64
        """
        return _CALL(CCR_PREDICT_INTERVAL, (self, X, aggregate_predictions, minimize_interval_width,
                                            allow_infinite_bounds), _CONTEXT)

    def predict(self, X, aggregate_predictions="mean"):
        """Point predictions (the fold models' mean or median, or the full model's with None).

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        aggregate_predictions : {"mean", "median"} or None, default "mean"

        Returns
        -------
        y_pred : Array of shape (n_samples,)
        """
        return _CALL(CCR_PREDICT, (self, X, aggregate_predictions), _CONTEXT)


class ConformalizedQuantileRegressor(_CheckMixin):
    """Conformalized quantile regression (CQR) over quantile regressors (MAPIE's class).

    ``fit`` trains three clones of a quantile regressor at the levels ``(1 - c) / 2``, ``(1 + c) / 2`` and 0.5
    (lower, upper, median); ``conformalize`` scores the conformalization rows against the lower and upper models'
    band; ``predict_interval`` returns the median model's prediction and the corrected band (see
    `conformalized_quantile_interval`).

    Parameters
    ----------
    estimator : mojolearn.QuantileRegressor, list of three estimators, or None, default None
        None uses ``mojolearn.QuantileRegressor(alpha=0.0)``. A single estimator must be a QuantileRegressor (its
        ``quantile`` is set for each model). A list ``[lower, upper, median]`` is used as given: cloned and fitted
        with ``prefit=False``, used fitted with ``prefit=True``.
    confidence_level : float, default 0.9
        One level, strictly between 0 and 1.
    prefit : bool, default False
        True: ``estimator`` is a list of three fitted estimators and ``fit`` is not called.
    device : {None, "gpu", "cpu"}, default None
        Where the conformal step runs: None on this installation's device (the GPU when there is one),
        ``"gpu"`` on the GPU, ``"cpu"`` on the CPU; the same bits on every device. The estimators run where their own ``device`` says.

    Attributes
    ----------
    estimators_ : list of the [lower, upper, median] models
    conformity_scores_ : Array of shape (n_conformalize, 2), float64 (``lo - y`` and ``y - hi``)

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> from mojolearn.conformal import ConformalizedQuantileRegressor
    >>> X = np.linspace(0.0, 1.0, 60).reshape(30, 2); y = X[:, 0] + 0.1 * np.sin(np.arange(30.0))
    >>> cqr = ConformalizedQuantileRegressor(confidence_level=0.8).fit(X[:20], y[:20]).conformalize(X[20:], y[20:])
    >>> np.asarray(cqr.predict_interval(X[:2])[1]).shape
    (2, 2, 1)
    """

    # py-out-owed: bindings/conformal_estimator_door.mojo:78 the wrapped estimator runs through its public door (est_call)
    def __init__(self, estimator=None, confidence_level=0.9, prefit=False, *, device=None):
        self.estimator = estimator
        self.confidence_level = confidence_level
        self.prefit = prefit
        self.device = device

    def fit(self, X_train, y_train, fit_params=None):
        """Fit the lower, upper and median quantile models (only with ``prefit=False``).

        Parameters
        ----------
        X_train : array-like of shape (n_samples, n_features)
        y_train : array-like of shape (n_samples,)
        fit_params : dict or None, default None
            Keyword arguments of the estimators' ``fit``.

        Returns
        -------
        self : ConformalizedQuantileRegressor
        """
        return _CALL(CQR_FIT, (self, X_train, y_train, fit_params), _CONTEXT)

    def conformalize(self, X_conformalize, y_conformalize, predict_params=None):
        """Score rows the models did not train on against the lower and upper models' band.

        Parameters
        ----------
        X_conformalize : array-like of shape (n_conformalize, n_features)
        y_conformalize : array-like of shape (n_conformalize,)
        predict_params : dict or None, default None
            Keyword arguments of the estimators' ``predict``.

        Returns
        -------
        self : ConformalizedQuantileRegressor
        """
        return _CALL(CQR_CONFORMALIZE, (self, X_conformalize, y_conformalize, predict_params), _CONTEXT)

    def predict_interval(self, X, minimize_interval_width=False, allow_infinite_bounds=False,
                         symmetric_correction=False):
        """The median model's predictions and the conformalized band.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        minimize_interval_width : bool, default False
            Has no effect (each end's correction is already its own conformal quantile).
        allow_infinite_bounds : bool, default False
            When the level needs more rows than were given, True returns infinite bounds; False the largest score.
        symmetric_correction : bool, default False
            True: one correction on both ends; False: each end its own (see `conformalized_quantile_interval`).

        Returns
        -------
        y_pred : the median model's predictions
        y_pred_intervals : Array of shape (n_samples, 2, 1), float64
        """
        return _CALL(CQR_PREDICT_INTERVAL, (self, X, minimize_interval_width, allow_infinite_bounds,
                                            symmetric_correction), _CONTEXT)

    def predict(self, X):
        """The median model's predictions.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)

        Returns
        -------
        y_pred : the median model's predictions
        """
        return _CALL(CQR_PREDICT, (self, X), _CONTEXT)
