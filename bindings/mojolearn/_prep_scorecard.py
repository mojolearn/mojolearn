# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Credit scorecards and inference statistics (lane scorecard-1, 2026-11-29): one native call each.

Every function hands its arguments to the prep family door (bindings/prep_owner_native_door.mojo), which reaches the
scorecard door (bindings/prep_scorecard_native_door.mojo) by one range test after every existing prep operation; the
computation is the scorecard table's (x_prep/scorecard_table.mojo), on the GPU image or its CPU column. The public
names are read through `_expansion_prep._EXPORTS`; this module imports only the encode owner's connection.
"""
from ._prep_encode import _ENCODE_CALL, _ENCODE_CONTEXT

__all__ = ["woe_binning", "woe_transform", "select_features_by_iv", "scorecard_points", "scorecard_score",
           "population_stability_index", "characteristic_stability_index", "ks_2samp", "scorecard_ks",
           "logistic_inference"]


def woe_binning(X, y, *, dtype="numerical", prebinning_method="cart", max_n_prebins=20, min_prebin_size=0.05,
                min_n_bins=None, max_n_bins=None, min_bin_size=None, max_bin_size=None, min_bin_n_nonevent=None,
                max_bin_n_nonevent=None, min_bin_n_event=None, max_bin_n_event=None, monotonic_trend="auto",
                min_event_rate_diff=0, special_codes=None, cat_cutoff=None, divergence="iv", solver="cp",
                max_pvalue=None, gamma=0, user_splits=None, cat_unknown=None, class_weight=None,
                outlier_detector=None, split_digits=None, outlier_params=None, user_splits_fixed=None,
                max_pvalue_policy="consecutive", mip_solver="bop", time_limit=100, verbose=False, device=None):
    """Optimal weight-of-evidence binning of every feature against a binary target.

    Follows optbinning's ``OptimalBinning`` for each column of ``X``: the non-missing, non-special values are
    prebinned, then adjacent prebins are merged into the bins that maximize the total information value (IV)
    under the constraints below. The merge is solved exactly by dynamic programming over the prebins: the
    result is the best partition of the prebins satisfying every constraint, so no external solver is used.
    Missing values (NaN) form their own bin, special codes another; for a categorical feature the categories
    rarer than ``cat_cutoff`` form an "others" bin and the remaining ones are ordered by event rate before
    prebinning. Features are binned independently and in parallel.

    The weight of evidence of a bin is ``ln(%non-events / %events)`` (0 for a bin without both), its IV
    ``(%non-events - %events) * WoE`` and its JS the Jensen-Shannon divergence term, the percentages taken over
    all records.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features) or (n_samples,)
        Feature values; NaN marks a missing value. Categorical features hold numeric category codes.
    y : array-like of shape (n_samples,)
        Binary target with exactly two classes; the larger label is the event.
    dtype : {'numerical', 'categorical'} or list of them, default 'numerical'
        The type of every feature, or one type per feature.
    prebinning_method : {'cart', 'quantile', 'uniform'}, default 'cart'
        Prebinning of numerical features: a best-first Gini decision tree, equal-frequency quantiles or an
        equal-width grid. Categorical features are always prebinned by the tree, on their event-rate order.
    max_n_prebins : int, default 20
        Maximum number of prebins (2 to 256).
    min_prebin_size : float, default 0.05
        Minimum fraction of records in a prebin (the tree's leaf size).
    min_n_bins, max_n_bins : int or None, default None
        Bounds on the number of bins (missing, special and others excluded).
    min_bin_size, max_bin_size : float or None, default None
        Bounds on the fraction of records in a bin.
    min_bin_n_nonevent, max_bin_n_nonevent, min_bin_n_event, max_bin_n_event : int or None, default None
        Bounds on the non-event and event counts of a bin.
    monotonic_trend : {'auto', 'auto_asc_desc', 'ascending', 'descending', 'peak', 'valley'} or None, default 'auto'
        The event-rate trend over the bins. ``'peak'`` rises then falls, ``'valley'`` falls then rises (a
        monotone trend is their limiting case). ``'auto'`` takes the best IV among ascending, descending, peak and
        valley; ``'auto_asc_desc'`` among ascending and descending; None imposes no trend.
    min_event_rate_diff : float, default 0
        Minimum event-rate difference between consecutive bins.
    special_codes : list of float or None, default None
        Values that go to the special bin.
    cat_cutoff : float or None, default None
        Categories with a smaller fraction of records go to the others bin.
    divergence : {'iv'}, default 'iv'
        The merge's objective.
    solver : {'cp', 'mip', 'dp'}, default 'cp'
        Every exact solver name runs the exact dynamic programme (the same optimum optbinning's CP and MIP solvers
        reach); optbinning's heuristic 'ls' raises NotImplementedError.
    mip_solver : str, default 'bop'; time_limit : float, default 100; verbose : bool, default False
        Accepted; the dynamic programme has no backend choice and no time limit, and prints nothing.
    max_pvalue_policy : {'consecutive', 'all'}, default 'consecutive'
        Only used with max_pvalue, which is not supported.
    max_pvalue, user_splits, user_splits_fixed, cat_unknown, class_weight : None
        Not supported; any other value raises NotImplementedError.
    outlier_detector, outlier_params, split_digits : None
        Not supported; any other value raises NotImplementedError.
    gamma : float, default 0
        Must be 0 (no IV regularization).
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device, 'cpu' runs on the CPU and 'gpu'
        requires a GPU installation. Other values raise ValueError.

    Returns
    -------
    binning : dict
        Per-feature binning tables. ``"n_bins"``, ``"splits"`` (a list of each numerical feature's split points: a
        value equal to a split goes to the bin above it), ``"categories"`` and ``"category_bins"`` (a list of each
        categorical feature's categories and their bin), ``"status"`` (``'OPTIMAL'``, ``'INFEASIBLE'`` when no
        partition meets the constraints and one bin is returned, or ``'NO_VALUES'``), ``"monotonic_trend"`` (the
        trend used), and the tables ``"count"``, ``"event"``, ``"non_event"``, ``"event_rate"``, ``"woe"``,
        ``"iv"`` and ``"js"`` of shape (n_features, max_n_bins + 3): row ``b`` for ``b < n_bins`` is bin ``b``,
        row ``max_n_bins`` the special bin, ``max_n_bins + 1`` the missing bin, ``max_n_bins + 2`` the others bin.
        ``"total_iv"`` and ``"total_js"`` hold each feature's totals. Pass the dict to :func:`woe_transform`,
        :func:`select_features_by_iv` and :func:`scorecard_points`.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> X = rng.normal(size=(2000, 3)).astype(np.float32)
    >>> y = (X[:, 0] + rng.normal(size=2000) > 0).astype(np.int64)
    >>> binning = mojolearn.woe_binning(X, y, monotonic_trend="ascending")
    >>> binning["total_iv"].shape
    (3,)
    """
    return _ENCODE_CALL(None, "woe_binning", (
        X, y, dtype, prebinning_method, max_n_prebins, min_prebin_size, min_n_bins, max_n_bins, min_bin_size,
        max_bin_size, min_bin_n_nonevent, max_bin_n_nonevent, min_bin_n_event, max_bin_n_event, monotonic_trend,
        min_event_rate_diff, special_codes, cat_cutoff, divergence, solver, max_pvalue, gamma, user_splits,
        cat_unknown, class_weight, outlier_detector, split_digits, outlier_params, user_splits_fixed, max_pvalue_policy,
        mip_solver, time_limit, verbose, device), _ENCODE_CONTEXT)


def woe_transform(X, binning, *, metric="woe", metric_special=0, metric_missing=0, show_digits=2, check_input=False,
                  device=None):
    """Transform values to the WoE, event rate or bin index of their bin.

    Follows optbinning's ``OptimalBinning.transform``. A category not seen by :func:`woe_binning` is
    transformed as a missing value.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features) or (n_samples,)
        Values of the binned features, in the same order.
    binning : dict
        The result of :func:`woe_binning`.
    metric : {'woe', 'event_rate', 'indices'}, default 'woe'
        The value returned per element. ``'indices'`` returns the table row (see :func:`woe_binning`).
    metric_special, metric_missing : float or 'empirical', default 0
        The value of special and missing elements; ``'empirical'`` uses their bin's metric.
    show_digits : int, default 2
        Only affects text labels, which are not supported.
    check_input : bool, default False
        The input is always checked.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Returns
    -------
    array of the shape of ``X``
        float32 metric values, or int32 rows for ``'indices'``.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> X = rng.normal(size=(1000, 2)).astype(np.float32)
    >>> y = (X[:, 0] > 0.3).astype(np.int64)
    >>> woe = mojolearn.woe_transform(X, mojolearn.woe_binning(X, y))
    >>> woe.shape
    (1000, 2)
    """
    return _ENCODE_CALL(None, "woe_transform", (X, binning, metric, metric_special, metric_missing, show_digits,
                                                check_input, device), _ENCODE_CONTEXT)


def select_features_by_iv(binning, *, min_iv=0.02, max_iv=None, top=None, device=None):
    """The features whose information value is within bounds, highest first.

    Follows optbinning's ``BinningProcess`` selection criteria on ``"iv"`` and scorecardpy's ``var_filter``.

    Parameters
    ----------
    binning : dict
        The result of :func:`woe_binning`.
    min_iv : float, default 0.02
        Minimum total IV.
    max_iv : float or None, default None
        Maximum total IV (None for no maximum).
    top : int or None, default None
        Keep at most this many features.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device, 'cpu' runs on the CPU and 'gpu'
        requires a GPU installation. Other values raise ValueError.

    Returns
    -------
    array of shape (n_selected,), int32
        Feature indices by total IV descending, a tie going to the lower index.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> X = rng.normal(size=(1000, 4)).astype(np.float32)
    >>> y = (X[:, 1] > 0).astype(np.int64)
    >>> mojolearn.select_features_by_iv(mojolearn.woe_binning(X, y), min_iv=0.1)[0]
    1
    """
    return _ENCODE_CALL(None, "select_features_by_iv", (binning, min_iv, max_iv, top, device), _ENCODE_CONTEXT)


def scorecard_points(binning, coef, intercept, *, scaling_method=None, scaling_method_params=None,
                     intercept_based=False, reverse_scorecard=False, rounding=False, device=None):
    """The scorecard points of every bin, from a logistic regression fitted on the WoE values.

    Follows optbinning's ``Scorecard``. With ``L = intercept + sum_j coef_j * WoE_j`` the model's log-odds of the
    event, the score is ``offset - factor * L`` (``offset + factor * L`` with ``reverse_scorecard``), shared
    evenly over the features: bin ``b`` of feature ``j`` has ``-(coef_j * WoE_jb + intercept / n_features) *
    factor + offset / n_features`` points.

    Parameters
    ----------
    binning : dict
        The result of :func:`woe_binning`.
    coef : array-like of shape (n_features,) or (1, n_features)
        The coefficients, for example ``LogisticRegression().fit(woe, y).coef_``.
    intercept : float or array-like of one element
        The intercept.
    scaling_method : {'pdo_odds', 'min_max'} or None, default None
        ``'pdo_odds'``: ``factor = pdo / ln 2``, the score being ``scorecard_points`` at non-event to event odds
        ``odds``, each bin ``-(coef * WoE + intercept / n_features) * factor + offset / n_features``.
        ``'min_max'``: the score's range over the bins is mapped onto ``[min, max]``. None: each bin's points are
        ``coef * WoE``, unscaled (optbinning's).
    scaling_method_params : dict or None, default None
        ``{'pdo': 20, 'odds': 50, 'scorecard_points': 600}`` for ``'pdo_odds'`` (these are the defaults of
        missing keys); ``{'min': ..., 'max': ...}`` for ``'min_max'``.
    intercept_based : bool, default False
        As optbinning: each feature's points are shifted so that its lowest bin has 0 points, and the sum of the
        shifted amounts is the separate intercept term (the total score is unchanged).
    reverse_scorecard : bool, default False
        Higher scores for a higher event probability: the sign of the ``coef * WoE`` term flips (optbinning's
        ``sense``), the intercept and offset terms stay.
    rounding : bool, default False
        Round the points to integers (half to even).
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Returns
    -------
    points : dict
        ``"points"``, float32 of shape (n_features, max_n_bins + 3) in the rows of the binning tables;
        ``"factor"``, ``"offset"``, ``"intercept_points"`` and the log-odds range ``"min_log_odds"``,
        ``"max_log_odds"``. Pass it to :func:`scorecard_score`.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> X = rng.normal(size=(1000, 2)).astype(np.float32)
    >>> y = (X[:, 0] > 0.3).astype(np.int64)
    >>> binning = mojolearn.woe_binning(X, y)
    >>> clf = mojolearn.LogisticRegression().fit(mojolearn.woe_transform(X, binning), y)
    >>> card = mojolearn.scorecard_points(binning, clf.coef_, clf.intercept_, scaling_method="pdo_odds")
    >>> mojolearn.scorecard_score(X, binning, card).shape
    (1000,)
    """
    return _ENCODE_CALL(None, "scorecard_points", (binning, coef, intercept, scaling_method, scaling_method_params,
                                                   intercept_based, reverse_scorecard, rounding, device),
                        _ENCODE_CONTEXT)


def scorecard_score(X, binning, points, *, device=None):
    """The score of every row: the sum of its bins' points (plus the intercept's points when intercept_based).

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        Values of the binned features, in the same order.
    binning : dict
        The result of :func:`woe_binning`.
    points : dict
        The result of :func:`scorecard_points`.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Returns
    -------
    array of shape (n_samples,), float32

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> X = rng.normal(size=(500, 2)).astype(np.float32)
    >>> y = (X[:, 1] > 0).astype(np.int64)
    >>> binning = mojolearn.woe_binning(X, y)
    >>> card = mojolearn.scorecard_points(binning, [-1.0, -1.0], 0.0, scaling_method="pdo_odds")
    >>> mojolearn.scorecard_score(X, binning, card).shape
    (500,)
    """
    return _ENCODE_CALL(None, "scorecard_score", (X, binning, points, device), _ENCODE_CONTEXT)


def population_stability_index(expected, actual, *, bins=10, strategy="quantile", eps=1e-4, device=None):
    """Population stability index (PSI) of one variable, such as a score.

    The bins come from the expected sample: its quantiles (``strategy='quantile'``) or an equal-width grid over
    its range (``'uniform'``), or the given interior edges; a value equal to an edge goes to the bin above it,
    NaN to a missing bin. ``PSI = sum (a - e) * ln(a / e)`` over the bins and the missing bin, with ``e`` and
    ``a`` the expected and actual proportions; a zero proportion counts as ``eps``.

    Parameters
    ----------
    expected, actual : array-like of shape (n_samples,)
        The reference and the new sample.
    bins : int or array-like, default 10
        The number of bins, or their interior edges (strictly increasing).
    strategy : {'quantile', 'uniform'}, default 'quantile'
        How the bins are taken from the expected sample.
    eps : float, default 1e-4
        The proportion used for an empty bin.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Returns
    -------
    result : dict
        ``"psi"``, ``"edges"``, and per bin (the missing bin last) ``"expected_count"``, ``"actual_count"``,
        ``"expected_pct"``, ``"actual_pct"`` and ``"contribution"``.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> e = rng.normal(size=5000).astype(np.float32)
    >>> a = rng.normal(0.2, 1.0, size=5000).astype(np.float32)
    >>> mojolearn.population_stability_index(e, a)["psi"] > 0
    True
    """
    return _ENCODE_CALL(None, "population_stability_index", (expected, actual, bins, strategy, eps, device),
                        _ENCODE_CONTEXT)


def characteristic_stability_index(expected, actual, *, bins=10, strategy="quantile", eps=1e-4, device=None):
    """Characteristic stability index (CSI) of every column: the PSI of each feature, in parallel.

    Parameters
    ----------
    expected, actual : array-like of shape (n_samples, n_features)
        The reference and the new samples, with the same columns.
    bins, strategy, eps, device
        As in :func:`population_stability_index`.

    Returns
    -------
    result : dict
        ``"csi"`` of shape (n_features,), ``"n_bins"``, ``"edges"`` (a list), and the per-bin tables of shape
        (n_features, n_bins_max + 1) (the missing bin last; rows past a feature's bins are 0).

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> e = rng.normal(size=(5000, 3)).astype(np.float32)
    >>> mojolearn.characteristic_stability_index(e, e)["csi"].shape
    (3,)
    """
    return _ENCODE_CALL(None, "characteristic_stability_index", (expected, actual, bins, strategy, eps, device),
                        _ENCODE_CONTEXT)


def ks_2samp(data1, data2, alternative="two-sided", method="auto", *, axis=0, nan_policy="propagate",
             keepdims=False, device=None):
    """Two-sample Kolmogorov-Smirnov test of goodness of fit.

    Follows ``scipy.stats.ks_2samp``. The statistic compares the two empirical distribution functions after every
    distinct pooled value. ``method='exact'`` computes the p-value exactly; ``'asymp'`` uses the limiting
    Kolmogorov distribution (two-sided) or Hodges' approximation (one-sided); ``'auto'`` is exact when both
    samples hold at most 10000 values. 2-D inputs are tested column by column, in parallel.

    Parameters
    ----------
    data1, data2 : array-like of shape (n,) or (n, n_columns)
        The two samples (their sizes may differ).
    alternative : {'two-sided', 'less', 'greater'}, default 'two-sided'
        ``'greater'``: the distribution function of ``data1`` lies above that of ``data2`` somewhere.
    method : {'auto', 'exact', 'asymp'}, default 'auto'
        How the p-value is computed.
    axis : int, default 0
        Only 0 is supported.
    nan_policy : {'propagate', 'raise'}, default 'propagate'
        A NaN gives NaN results, or raises ValueError.
    keepdims : bool, default False
        Only False is supported.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Returns
    -------
    result : KstestResult
        SciPy's result: the pair ``(statistic, pvalue)``, with the attributes ``statistic``, ``pvalue``,
        ``statistic_location`` (the value where the statistic is attained) and ``statistic_sign`` (+1 when
        ``data1``'s distribution function is above); numbers for 1-D samples, arrays for 2-D ones.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> statistic, pvalue = mojolearn.ks_2samp(rng.normal(size=300), rng.normal(0.5, 1.0, size=200))
    >>> pvalue < 0.05
    True
    """
    return _ENCODE_CALL(None, "ks_2samp", (data1, data2, alternative, method, axis, nan_policy, keepdims,
                                           KstestResult, device), _ENCODE_CONTEXT)


def scorecard_ks(y_true, y_score, *, device=None):
    """The Kolmogorov-Smirnov statistic of a score between the events and the non-events.

    The maximum distance between the score's distribution functions over the events (the larger label of
    ``y_true``) and the non-events, the score where it is attained and the two-sided p-value of
    :func:`ks_2samp`.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        Binary target with exactly two classes.
    y_score : array-like of shape (n_samples,)
        The scores or predicted probabilities.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Returns
    -------
    result : dict
        ``"statistic"``, ``"pvalue"``, ``"threshold"``, ``"n_event"`` and ``"n_non_event"``.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> y = rng.integers(0, 2, 1000)
    >>> s = (y + rng.normal(size=1000)).astype(np.float32)
    >>> mojolearn.scorecard_ks(y, s)["statistic"] > 0.2
    True
    """
    return _ENCODE_CALL(None, "scorecard_ks", (y_true, y_score, device), _ENCODE_CONTEXT)


def logistic_inference(estimator, X, y, *, cov_type="nonrobust", alpha=0.05, device=None):
    """Statsmodels-style inference for a fitted binary LogisticRegression.

    The fitted coefficients are used as they are (nothing is refitted): the covariance is the inverse of the
    observed information ``X' W X`` at the fit (``W = p (1 - p)``), with ``1 / C`` added on the coefficients'
    diagonal for an L2-penalized fit (the penalized Hessian, so its standard errors describe the penalized
    estimate), or the HC0 / HC1 sandwich. The statistics follow statsmodels' ``Logit`` results; parameters are
    ordered with the intercept first (``'const'``).

    Parameters
    ----------
    estimator : LogisticRegression
        A fitted two-class mojolearn LogisticRegression with ``penalty='l2'`` or None and no ``class_weight``.
    X : array-like of shape (n_samples, n_features)
        The data it was fitted on.
    y : array-like of shape (n_samples,)
        Its targets.
    cov_type : {'nonrobust', 'HC0', 'HC1'}, default 'nonrobust'
        The covariance estimator.
    alpha : float, default 0.05
        The confidence intervals' level is ``1 - alpha``.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Returns
    -------
    result : LogitInferenceResults
        statsmodels' result attributes: ``params``, ``bse``, ``tvalues`` (the z statistics), ``pvalues``,
        ``exog_names``, ``llf``, ``llnull`` (the constant-only model), ``llr``, ``llr_pvalue``, ``prsquared``
        (McFadden), ``aic``, ``bic``, ``df_model``, ``df_resid``, ``nobs``, ``k_constant``, ``cov_type`` and
        ``penalized``; the methods ``conf_int()`` (n_params x 2) and ``cov_params()``.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> X = rng.normal(size=(1000, 3)).astype(np.float32)
    >>> y = (X[:, 0] - X[:, 1] + rng.logistic(size=1000) > 0).astype(np.int64)
    >>> clf = mojolearn.LogisticRegression(penalty=None).fit(X, y)
    >>> mojolearn.logistic_inference(clf, X, y).pvalues.shape
    (4,)
    """
    return _ENCODE_CALL(None, "logistic_inference", (estimator, X, y, cov_type, alpha, LogitInferenceResults, device),
                        _ENCODE_CONTEXT)


class KstestResult(tuple):
    """The result of :func:`ks_2samp`, SciPy's ``KstestResult``: the pair ``(statistic, pvalue)``.

    Attributes
    ----------
    statistic : float or array
        The KS statistic.
    pvalue : float or array
        Its p-value.
    statistic_location : float or array
        The pooled value where the statistic is attained.
    statistic_sign : int or array
        +1 when the first sample's distribution function is above the second's there, else -1.
    """

    # SciPy's tuple bunch (scipy/stats/_stats_py.py:7456-7457): the pair's names and the two extra attributes
    _fields = ("statistic", "pvalue")
    _extra_fields = ("statistic_location", "statistic_sign")
    _field_defaults = {}

    def _asdict(self):
        """The fields and the extra attributes as a dict, as SciPy's ``_asdict`` (the door sets all four in the
        instance dictionary)."""
        return dict(self.__dict__)


class LogitInferenceResults:
    """The result of :func:`logistic_inference`, with statsmodels' ``Logit`` result names (see there)."""

    def conf_int(self, alpha=0.05):
        """The confidence intervals of the parameters, shape (n_params, 2).

        Parameters
        ----------
        alpha : float or None, default 0.05
            The intervals' level is ``1 - alpha`` (statsmodels' ``conf_int(alpha=0.05)``); None uses the
            ``alpha`` given to :func:`logistic_inference`.

        Examples
        --------
        >>> import numpy as np
        >>> from mojolearn import LogisticRegression, logistic_inference
        >>> X = np.linspace(-2.0, 2.0, 40, dtype=np.float32).reshape(-1, 1)
        >>> y = (X[:, 0] + np.sin(7.0 * X[:, 0]) > 0).astype(np.int64)
        >>> r = logistic_inference(LogisticRegression(penalty=None).fit(X, y), X, y)
        >>> r.conf_int(0.1).shape
        (2, 2)
        """
        # one native call (lane audit-python: the level was compared, and another one refused, here)
        return _ENCODE_CALL(None, "logistic_conf_int", (self, alpha), _ENCODE_CONTEXT)

    def cov_params(self):
        """The covariance matrix of the parameters, shape (n_params, n_params)."""
        return self._cov_params  # glue: the stored native array
