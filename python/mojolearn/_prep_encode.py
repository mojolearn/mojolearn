# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The estimators and functions of the x_prep encode owner (bindings/prep_owner_native_door.mojo):
the encoders, the imputers, the discretizer, SplineTransformer, the label transformers, the
univariate scores, SelectKBest and RFE, with the owner's import-time connection and the
composition door IterativeImputer and RFE enter.

Two owners are joined to this one natively and load with it: the stateless owner
(`_prep_stateless`: SelectKBest and RFE take `_SelectorMixin`'s transform) and the classifier owner
(`_prep_classify`: RFE and the mutual-information functions run their programs on its arena-runner
context, `select_context`).

Moved whole out of `_expansion_prep.py` (lane py-algo-b, 2026-11-28); `_expansion_prep`,
`feature_selection`, `impute` and the public names still name these classes.
"""
import os

from ._prep_common import _PrepBase, _X_PREP2_QSELECT
from ._prep_stateless import _SelectorMixin
from ._feature_names import names_rule, ONE_TO_ONE, ONEHOT, SPLINE, KBINS, KEEP_INDICATOR, TARGET
# The package's connection pass hands the model-selection entry to this owner's
# context through the door (`_families._connect_pass` reads
# `_expansion_prep._ENCODE_CONTEXT`); the door is loaded with this module so
# that happens however this module was first imported. The door imports no
# estimator module at its top.
from . import _expansion_prep  # noqa: F401

__all__ = ["f_classif", "rank_genes_groups", "f_regression", "r_regression", "chi2", "mutual_info_classif",
           "mutual_info_regression", "OrdinalEncoder", "OneHotEncoder", "TargetEncoder", "SimpleImputer",
           "KBinsDiscretizer", "SplineTransformer", "LabelEncoder", "LabelBinarizer", "MultiLabelBinarizer",
           "IterativeImputer", "SelectKBest", "RFE"]


# ---------------------------------------------------------------- encoders


class _EncodeFitTransform:
    """The encoders' and imputer's `fit_transform`: one call into the encode owner.
    Each owner binds these functions into its own namespace (`name = Holder.name`)
    instead of inheriting them: the native integrity checks walk every class's
    ancestry on each call, so an extra base would add work to every call."""

    def fit_transform(self, X, y=None, **fit_params):
        """Fit to ``X``, then transform ``X``.

        Returns
        -------
        array
            The transformed data.
        """
        return _ENCODE_CALL(self, "fit_transform", (X, y, fit_params), _ENCODE_CONTEXT)


class OrdinalEncoder(_PrepBase):
    """Encode numeric categorical features as integer codes.

    Follows scikit-learn's ``OrdinalEncoder`` for numeric columns. Each value is replaced by its index
    among its column's sorted distinct training values, returned as float32. NaN is a category: when a
    column holds NaN in fit, NaN sorts last and is written as ``encoded_missing_value``. Columns of
    strings or other objects are not supported.

    Parameters
    ----------
    categories : 'auto' or list of array-like, default 'auto'
        ``'auto'`` takes the categories from the training data. Otherwise one list per column, numeric,
        sorted ascending, without duplicates in float32 and with NaN (if present) last; anything else
        raises ``ValueError``.
    dtype : default None
        Accepted for scikit-learn compatibility; the output is always float32.
    handle_unknown : {'error', 'use_encoded_value'}, default 'error'
        ``'error'`` raises ``ValueError`` when transform (or fit, with given ``categories``) meets a
        value outside the categories. ``'use_encoded_value'`` writes ``unknown_value`` instead.
    unknown_value : float or None, default None
        Code for unknown values under ``handle_unknown='use_encoded_value'``; must be a number (NaN is
        allowed) and must not equal a code already used by a category (``ValueError``).
    encoded_missing_value : float, default NaN
        Code written for NaN. Must be a number and must not equal a code used by a known category.
    min_frequency : int or float, default None
        Categories seen fewer times than this (an int ``>= 1``, or a fraction of the rows in
        ``(0, 1)``) are grouped into one infrequent code placed after the frequent ones. The NaN
        category is never grouped.
    max_categories : int, default None
        Upper limit on output codes per column, counting the infrequent code; must be ``>= 1``.

    Attributes
    ----------
    categories_ : list of arrays
        Sorted categories of each column, float32, NaN last when present.
    ``n_features_in_`` : int
        Number of columns seen in fit.
    numeric_mode_ : str
        Numeric mode the estimator was fitted in; transform runs in the same mode.

    Notes
    -----
    ``inverse_transform`` maps codes back to categories. Where scikit-learn returns ``None`` (an unknown
    value) or the string ``'infrequent_sklearn'`` (the infrequent code), the result here is NaN, since
    the output is a float array. A code that names no category raises ``ValueError``. Unlike
    scikit-learn, ``unknown_value`` may not equal the infrequent code.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> X = np.array([[3.0, 10.0], [1.0, 20.0], [3.0, 10.0]], dtype=np.float32)
    >>> mojolearn.OrdinalEncoder().fit_transform(X)
    """
    fit_transform = _EncodeFitTransform.fit_transform
    # Member ABI mark (family 35 Prep, kind 10; core/prep_member.mojo): callers
    # run every form natively (given categories, infrequent grouping; lane mf-enc6).
    _mojolearn_member = (35, 10)
    # One native call per public method; the native owner runs the whole
    # lifecycle (bindings/public_lifecycle_owner_door.mojo), so no `_mode` wrappers.
    _mojolearn_native_public = True
    # scikit-learn tags, read by `_mode.sklearn_tags`
    _sklearn_input_tags = {"allow_nan": True, "categorical": True}
    _parameters = ("categories", "dtype", "handle_unknown", "unknown_value", "encoded_missing_value",
                   "min_frequency", "max_categories", "device")
    #: This class takes `device=`: the check builds its other side as the same
    #: estimator on the other device, in this process (`_check_both.on_device`).
    _mojolearn_device = True

    #: Output names, scikit-learn's (bindings/feature_names_pack.mojo); with it the class has `set_output`.
    get_feature_names_out = names_rule(ONE_TO_ONE)

    def __init__(self, *, categories="auto", dtype=None, handle_unknown="error", unknown_value=None,
                 encoded_missing_value=float("nan"), min_frequency=None, max_categories=None, device=None):
        self.categories = categories
        self.dtype = dtype
        self.handle_unknown = handle_unknown
        self.unknown_value = unknown_value
        self.encoded_missing_value = encoded_missing_value
        self.min_frequency = min_frequency
        self.max_categories = max_categories
        self.device = device

    def vendor_used(self):
        """The backend this estimator runs on.

        Returns
        -------
        str
            ``'metal'``, ``'cuda'``, ``'hip'`` or ``'cpu'``, read from the compiled
            binary the estimator uses.
        """
        return _ENCODE_CALL(self, "vendor_used", (), _ENCODE_CONTEXT)

    def numeric_mode_used(self):
        """The numeric mode this estimator runs in.

        Returns
        -------
        str
            ``'identical'`` or ``'fast'``, read from the compiled binary the
            estimator uses, not from the argument it was given.
        """
        return _ENCODE_CALL(self, "numeric_mode_used", (), _ENCODE_CONTEXT)

    def fit(self, X, y=None):
        return _ENCODE_CALL(self, "fit", (X, y), _ENCODE_CONTEXT)

    def transform(self, X):
        return _ENCODE_CALL(self, "transform", (X,), _ENCODE_CONTEXT)

    def inverse_transform(self, X):
        return _ENCODE_CALL(self, "inverse_transform", (X,), _ENCODE_CONTEXT)


class OneHotEncoder(_PrepBase):
    """Encode numeric categorical features as one-hot columns.

    Follows scikit-learn's ``OneHotEncoder`` for numeric columns. Each column becomes a block of 0/1
    float32 columns, one per category (minus a dropped one, see ``drop``). The output is always a
    dense float32 array, whatever ``sparse_output`` says. NaN is a category and sorts last. Columns of
    strings or other objects are not supported.

    Parameters
    ----------
    categories : 'auto' or list of array-like, default 'auto'
        ``'auto'`` takes the categories from the training data. Otherwise one list per column, numeric,
        sorted ascending, without duplicates in float32 and with NaN (if present) last.
    drop : {None, 'first', 'if_binary'} or array-like, default None
        Category to leave out of each block: none, the first, the first of two-category columns only, or
        one given category per column. Dropping a category that is not in the training data, or one
        grouped as infrequent, raises ``ValueError``.
    sparse_output : bool, default True
        Accepted for scikit-learn compatibility; the output is always dense.
    dtype : default None
        Accepted for scikit-learn compatibility; the output is always float32.
    handle_unknown : {'error', 'ignore', 'infrequent_if_exist', 'warn'}, default 'error'
        ``'error'`` raises ``ValueError`` on a value outside the categories. ``'ignore'`` writes an
        all-zero block. ``'infrequent_if_exist'`` and ``'warn'`` send the value to the column's
        infrequent category when it has one, otherwise an all-zero block; ``'warn'`` (and ``'ignore'`` or
        ``'infrequent_if_exist'`` together with ``drop``) issues a ``UserWarning``.
    min_frequency : int or float, default None
        Categories seen fewer times than this (an int ``>= 1``, or a fraction of the rows in
        ``(0, 1)``) are grouped into one infrequent column, the last of the feature's block.
    max_categories : int, default None
        Upper limit on output columns per feature, counting the infrequent column; must be ``>= 1``.
    feature_name_combiner : str, default 'concat'
        Accepted for scikit-learn compatibility.

    Attributes
    ----------
    categories_ : list of arrays
        Sorted categories of each column, float32, NaN last when present.
    drop_idx_ : list or None
        Index into ``categories_[j]`` of the dropped category of each column (None for no drop).
    ``n_features_in_`` : int
        Number of columns seen in fit.
    numeric_mode_ : str
        Numeric mode the estimator was fitted in; transform runs in the same mode.

    Notes
    -----
    ``inverse_transform`` takes each block's largest entry. An all-zero block decodes to the dropped
    category; with no dropped category it decodes to NaN where scikit-learn would return ``None``
    (under ``handle_unknown='ignore'``, or under ``'infrequent_if_exist'`` or ``'warn'`` for a column
    without an infrequent category), and raises ``ValueError`` otherwise. The infrequent column
    decodes to NaN where scikit-learn returns ``'infrequent_sklearn'``.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> X = np.array([[0.0, 1.0], [1.0, 1.0], [2.0, 0.0]], dtype=np.float32)
    >>> mojolearn.OneHotEncoder(drop="first").fit_transform(X)
    """
    fit_transform = _EncodeFitTransform.fit_transform
    # Member ABI mark (family 35 Prep, kind 11; core/prep_member.mojo): callers
    # run every form natively (given categories, infrequent grouping, a drop per
    # column, every handle_unknown: the transform's warnings are notice words; lane mf-enc6).
    _mojolearn_member = (35, 11)
    # One native call per public method; the native owner runs the whole
    # lifecycle (bindings/public_lifecycle_owner_door.mojo), so no `_mode` wrappers.
    _mojolearn_native_public = True
    # scikit-learn tags, read by `_mode.sklearn_tags`
    _sklearn_input_tags = {"allow_nan": True, "categorical": True}
    _parameters = ("categories", "drop", "sparse_output", "dtype", "handle_unknown", "min_frequency",
                   "max_categories", "feature_name_combiner", "device")
    #: This class takes `device=`: the check builds its other side as the same
    #: estimator on the other device, in this process (`_check_both.on_device`).
    _mojolearn_device = True

    #: Output names: `<feature>_<category>`, scikit-learn's (bindings/feature_names_pack.mojo); with it the
    #: class has `set_output`.
    get_feature_names_out = names_rule(ONEHOT)

    def __init__(self, *, categories="auto", drop=None, sparse_output=True, dtype=None, handle_unknown="error",
                 min_frequency=None, max_categories=None, feature_name_combiner="concat", device=None):
        self.categories = categories
        self.drop = drop
        self.sparse_output = sparse_output
        self.dtype = dtype
        self.handle_unknown = handle_unknown
        self.min_frequency = min_frequency
        self.max_categories = max_categories
        self.feature_name_combiner = feature_name_combiner
        self.device = device

    def vendor_used(self):
        """The backend this estimator runs on.

        Returns
        -------
        str
            ``'metal'``, ``'cuda'``, ``'hip'`` or ``'cpu'``, read from the compiled
            binary the estimator uses.
        """
        return _ENCODE_CALL(self, "vendor_used", (), _ENCODE_CONTEXT)

    def numeric_mode_used(self):
        """The numeric mode this estimator runs in.

        Returns
        -------
        str
            ``'identical'`` or ``'fast'``, read from the compiled binary the
            estimator uses, not from the argument it was given.
        """
        return _ENCODE_CALL(self, "numeric_mode_used", (), _ENCODE_CONTEXT)

    def fit(self, X, y=None):
        return _ENCODE_CALL(self, "fit", (X, y), _ENCODE_CONTEXT)

    def transform(self, X):
        return _ENCODE_CALL(self, "transform", (X,), _ENCODE_CONTEXT)

    def inverse_transform(self, X):
        return _ENCODE_CALL(self, "inverse_transform", (X,), _ENCODE_CONTEXT)


# ---------------------------------------------------------------- target encoder


# The fold shuffle draws from random_state by splitmix64 (sklearn draws numpy's).
# A training value outside a given categories list: sklearn codes it as the first
# category, this class leaves it out of the statistics (x_prep/NOT_IMPLEMENTED.tsv).
class TargetEncoder(_PrepBase):
    """Encode numeric categorical features by the target mean of each category.

    Follows scikit-learn's ``TargetEncoder`` for numeric category columns. Each category is replaced by a
    shrunk mean of the target over the rows in that category. Binary, continuous and multiclass targets
    are supported; a multiclass target produces one output column per class for each feature.
    Computation is float32.

    ``fit_transform`` cross-fits: each row is encoded with statistics learned from the other folds, as in
    scikit-learn. ``transform`` (and ``fit`` followed by ``transform``) uses statistics from all the
    training rows, so ``fit(X, y).transform(X)`` differs from ``fit_transform(X, y)``.

    Parameters
    ----------
    categories : 'auto' or list of array-like, default 'auto'
        ``'auto'`` takes the categories from the training data. Otherwise one list per column, numeric and
        sorted ascending. A training value outside a given list is left out of every category's
        statistics but still counts toward the target mean; scikit-learn codes it as the first category
        instead.
    target_type : {'auto', 'binary', 'continuous', 'multiclass'}, default 'auto'
        Type of the target; ``'auto'`` infers it from ``y``.
    smooth : 'auto' or float, default 'auto'
        Shrinkage toward the target mean: ``'auto'`` uses an empirical Bayes estimate, a float ``>= 0``
        sets it directly.
    cv : int, mojolearn splitter or list of index pairs, default 5
        Folds for ``fit_transform``. An int ``>= 2`` uses KFold for a continuous target and
        StratifiedKFold otherwise. A mojolearn splitter (such as :class:`KFold`; its ``split(X, y)``) or
        a list or tuple of ``(train, test)`` index arrays is also accepted; any other object raises
        ``TypeError``. The test folds must cover every row exactly once (``ValueError`` otherwise), and
        each fold's training rows must be all the other rows (``NotImplementedError`` otherwise).
    shuffle : bool, default True
        Shuffle the rows before splitting into folds.
    random_state : int or None, default None
        Seed for the shuffle. None uses seed 0, so repeated fits give the same folds. The shuffle uses
        mojolearn's own generator, so folds differ from scikit-learn's for the same seed.

    Attributes
    ----------
    categories_ : list of arrays
        Sorted categories of each column, float32.
    encodings_ : list of arrays
        Per-column encoding of each category (times the number of classes for a multiclass target).
    target_type_ : str
        Target type used for the fit.
    target_mean_ : array
        Mean of the target (one value per class for a multiclass target).
    classes_ : array or None
        Class labels for a binary or multiclass target, None for a continuous one.
    ``n_features_in_`` : int
        Number of columns seen in fit.
    numeric_mode_ : str
        Numeric mode the estimator was fitted in; transform runs in the same mode.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> X = rng.integers(0, 10, (1000, 3)).astype(np.float32)
    >>> y = rng.random(1000).astype(np.float32)
    >>> Xt = mojolearn.TargetEncoder().fit_transform(X, y)
    """
    # One native call per public method; the native owner runs the whole
    # lifecycle (bindings/public_lifecycle_owner_door.mojo), so no `_mode` wrappers.
    _mojolearn_native_public = True
    # scikit-learn tags, read by `_mode.sklearn_tags`
    _sklearn_input_tags = {"allow_nan": True, "categorical": True}
    _sklearn_target_tags = {"required": True}
    _parameters = ("categories", "target_type", "smooth", "cv", "shuffle", "random_state", "device")
    #: This class takes `device=`: the check builds its other side as the same
    #: estimator on the other device, in this process (`_check_both.on_device`).
    _mojolearn_device = True

    #: Output names, scikit-learn's (bindings/feature_names_pack.mojo); with it the class has `set_output`.
    get_feature_names_out = names_rule(TARGET)

    def __init__(self, categories="auto", target_type="auto", smooth="auto", cv=5, shuffle=True,
                 random_state=None, device=None):
        self.categories = categories
        self.target_type = target_type
        self.smooth = smooth
        self.cv = cv
        self.shuffle = shuffle
        self.random_state = random_state
        self.device = device

    def vendor_used(self):
        """The backend this estimator runs on.

        Returns
        -------
        str
            ``'metal'``, ``'cuda'``, ``'hip'`` or ``'cpu'``, read from the compiled
            binary the estimator uses.
        """
        return _ENCODE_CALL(self, "vendor_used", (), _ENCODE_CONTEXT)

    def numeric_mode_used(self):
        """The numeric mode this estimator runs in.

        Returns
        -------
        str
            ``'identical'`` or ``'fast'``, read from the compiled binary the
            estimator uses, not from the argument it was given.
        """
        return _ENCODE_CALL(self, "numeric_mode_used", (), _ENCODE_CONTEXT)

    def fit(self, X, y):
        return _ENCODE_CALL(self, "fit", (X, y), _ENCODE_CONTEXT)

    def fit_transform(self, X, y):
        """Fit to ``X`` and ``y``, then encode ``X`` with cross fitting.

        Returns
        -------
        array
            The cross-fitted encodings of ``X``.
        """
        return _ENCODE_CALL(self, "fit_transform", (X, y, None), _ENCODE_CONTEXT)

    def transform(self, X):
        return _ENCODE_CALL(self, "transform", (X,), _ENCODE_CONTEXT)


# ---------------------------------------------------------------- imputer
# A callable strategy is sklearn's `strategy(masked_X[:, j].compressed())`: it
# runs in Python on the host, over each column's non-NaN float32
# values compacted on the device (p2m_sel_*); the fill runs on the device.
class SimpleImputer(_PrepBase):
    """Replace missing values with a per-column statistic.

    Follows scikit-learn's ``SimpleImputer`` for numeric data. Missing entries (``missing_values``) are
    replaced by each column's mean, median, most frequent value or a constant. Input and output are
    float32.

    A column with no observed values in fit is dropped from the output, unless ``keep_empty_features``
    is set; then it is filled with 0 (or with ``fill_value`` under ``strategy='constant'``).

    Parameters
    ----------
    missing_values : float, default NaN
        Value that marks a missing entry.
    strategy : {'mean', 'median', 'most_frequent', 'constant'}, default 'mean'
        ``'median'`` uses numpy's linear percentile of the non-missing entries; ``'most_frequent'``
        picks the smallest value on a tie. Any other value, including a callable, raises ``ValueError``.
    fill_value : float or None, default None
        Value used by ``strategy='constant'``; None means 0. Must be numeric (``TypeError`` otherwise).
    copy : bool, default True
        Accepted for scikit-learn compatibility; transform always returns a new array.
    add_indicator : bool, default False
        Append missing-indicator columns (1.0 where missing) for the features that had a missing value
        in fit, as scikit-learn's ``MissingIndicator``.
    keep_empty_features : bool, default False
        Keep columns that had no observed values in fit.

    Attributes
    ----------
    statistics_ : array of shape (n_features,)
        Fill value of each column (NaN for an all-missing column unless ``keep_empty_features``).
    ``n_features_in_`` : int
        Number of columns seen in fit.
    numeric_mode_ : str
        Numeric mode the estimator was fitted in; transform runs in the same mode.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> X = np.array([[1.0, np.nan], [3.0, 4.0], [np.nan, 8.0]], dtype=np.float32)
    >>> mojolearn.SimpleImputer(strategy="median").fit_transform(X)
    """
    fit_transform = _EncodeFitTransform.fit_transform
    # One native call per public method; the native owner runs the whole
    # lifecycle (bindings/public_lifecycle_owner_door.mojo), so no `_mode` wrappers.
    _mojolearn_native_public = True
    # scikit-learn tags, read by `_mode.sklearn_tags`
    _sklearn_input_tags = {"allow_nan": True}
    _parameters = ("missing_values", "strategy", "fill_value", "copy", "add_indicator", "keep_empty_features",
                   "device")
    #: This class takes `device=`: the check builds its other side as the same
    #: estimator on the other device, in this process (`_check_both.on_device`).
    _mojolearn_device = True
    #: The member ABI mark (family 35 Prep, kind 7): model selection and the
    #: meta-estimators run this class through its native member entry
    #: (core/prep_member.mojo).
    _mojolearn_member = (35, 7)

    #: Output names: the kept input names, then the indicators', scikit-learn's
    #: (bindings/feature_names_pack.mojo, the fitted `_keep` and `_indicator`); with it the class has `set_output`.
    get_feature_names_out = names_rule(KEEP_INDICATOR)

    def __init__(self, *, missing_values=float("nan"), strategy="mean", fill_value=None, copy=True,
                 add_indicator=False, keep_empty_features=False, device=None):
        self.missing_values = missing_values
        self.strategy = strategy
        self.fill_value = fill_value
        self.copy = copy
        self.add_indicator = add_indicator
        self.keep_empty_features = keep_empty_features
        self.device = device

    def vendor_used(self):
        """The backend this estimator runs on.

        Returns
        -------
        str
            ``'metal'``, ``'cuda'``, ``'hip'`` or ``'cpu'``, read from the compiled
            binary the estimator uses.
        """
        return _ENCODE_CALL(self, "vendor_used", (), _ENCODE_CONTEXT)

    def numeric_mode_used(self):
        """The numeric mode this estimator runs in.

        Returns
        -------
        str
            ``'identical'`` or ``'fast'``, read from the compiled binary the
            estimator uses, not from the argument it was given.
        """
        return _ENCODE_CALL(self, "numeric_mode_used", (), _ENCODE_CONTEXT)

    def fit(self, X, y=None):
        return _ENCODE_CALL(self, "fit", (X, y), _ENCODE_CONTEXT)

    def transform(self, X):
        return _ENCODE_CALL(self, "transform", (X,), _ENCODE_CONTEXT)


# ---------------------------------------------------------------- discretizer
# Above `subsample` rows the with-replacement resample is drawn from
# random_state by splitmix64 (sklearn draws numpy's). Weighted 'quantile' edges
# follow sklearn's `_weighted_percentile`; with sample_weight above `subsample`
# rows the weights drive the resample and are then spent.
class KBinsDiscretizer(_PrepBase):
    """Bin continuous features into intervals.

    Follows scikit-learn's ``KBinsDiscretizer``. Each column is split into ``n_bins`` intervals and each
    value is replaced by its bin index or a one-hot block. One-hot output is always a dense float32 array.
    A constant column gets a single bin with edges ``(-inf, inf)``.

    Parameters
    ----------
    n_bins : int or array-like of int, default 5
        Number of bins, one value for all columns or one per column; each must be ``>= 2``.
    encode : {'onehot', 'onehot-dense', 'ordinal'}, default 'onehot'
        Output encoding. ``'onehot'`` returns a dense array, the same as ``'onehot-dense'``.
    strategy : {'uniform', 'quantile', 'kmeans'}, default 'quantile'
        ``'uniform'``: equal-width bins. ``'quantile'``: edges at the quantiles given by
        ``quantile_method``. ``'kmeans'``: 1-D k-means started from the uniform bin centers.
    quantile_method : str, default 'averaged_inverted_cdf'
        numpy quantile method for ``strategy='quantile'``: ``'averaged_inverted_cdf'``,
        ``'inverted_cdf'``, ``'closest_observation'``, ``'interpolated_inverted_cdf'``, ``'hazen'``,
        ``'weibull'``, ``'linear'``, ``'median_unbiased'`` or ``'normal_unbiased'``.
    dtype : default None
        Accepted for scikit-learn compatibility; the output is always float32.
    subsample : int or None, default 200000
        Above this many rows, fit uses a resample of ``subsample`` rows drawn with replacement. None
        uses every row.
    random_state : int or None, default None
        Seed for the resample. None uses seed 0. The draw uses mojolearn's own generator, so the rows
        differ from scikit-learn's for the same seed.

    Attributes
    ----------
    bin_edges_ : list of arrays
        Edges of each column's bins.
    n_bins_ : array of int64
        Number of bins of each column (fewer than requested for a constant column).
    ``n_features_in_`` : int
        Number of columns seen in fit.
    numeric_mode_ : str
        Numeric mode the estimator was fitted in; transform runs in the same mode.

    Notes
    -----
    ``fit`` accepts ``sample_weight`` (nonnegative, not all zero). It weights the quantile edges (only
    ``'averaged_inverted_cdf'`` and ``'inverted_cdf'`` are allowed with weights, as in scikit-learn;
    other methods raise ``ValueError``), the uniform range (minimum and maximum over rows of nonzero
    weight) and the k-means fit. Above ``subsample`` rows the weights instead drive a weighted resample.

    ``inverse_transform`` returns each bin's center. An all-zero one-hot block or a code that names no
    bin raises ``ValueError``.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> X = np.random.default_rng(0).random((1000, 4), dtype=np.float32)
    >>> Xt = mojolearn.KBinsDiscretizer(n_bins=4, encode="ordinal").fit_transform(X)
    """
    fit_transform = _EncodeFitTransform.fit_transform
    # One native call per public method; the native owner runs the whole
    # lifecycle (bindings/public_lifecycle_owner_door.mojo), so no `_mode` wrappers.
    _mojolearn_native_public = True
    _parameters = ("n_bins", "encode", "strategy", "quantile_method", "dtype", "subsample", "random_state", "device")
    #: This class takes `device=`: the check builds its other side as the same
    #: estimator on the other device, in this process (`_check_both.on_device`).
    _mojolearn_device = True
    #: The member ABI mark (family 35 Prep, kind 8): model selection and the
    #: meta-estimators run this class through its native member entry
    #: (core/prep_member.mojo).
    _mojolearn_member = (35, 8)

    #: Output names, scikit-learn's (bindings/feature_names_pack.mojo); with it the class has `set_output`.
    get_feature_names_out = names_rule(KBINS)

    def __init__(self, n_bins=5, *, encode="onehot", strategy="quantile", quantile_method="averaged_inverted_cdf",
                 dtype=None, subsample=200_000, random_state=None, device=None):
        self.n_bins = n_bins
        self.encode = encode
        self.strategy = strategy
        self.quantile_method = quantile_method
        self.dtype = dtype
        self.subsample = subsample
        self.random_state = random_state
        self.device = device

    def vendor_used(self):
        """The backend this estimator runs on.

        Returns
        -------
        str
            ``'metal'``, ``'cuda'``, ``'hip'`` or ``'cpu'``, read from the compiled
            binary the estimator uses.
        """
        return _ENCODE_CALL(self, "vendor_used", (), _ENCODE_CONTEXT)

    def numeric_mode_used(self):
        """The numeric mode this estimator runs in.

        Returns
        -------
        str
            ``'identical'`` or ``'fast'``, read from the compiled binary the
            estimator uses, not from the argument it was given.
        """
        return _ENCODE_CALL(self, "numeric_mode_used", (), _ENCODE_CONTEXT)

    def fit(self, X, y=None, sample_weight=None):
        return _ENCODE_CALL(self, "fit", (X, y, sample_weight), _ENCODE_CONTEXT)

    def transform(self, X):
        return _ENCODE_CALL(self, "transform", (X,), _ENCODE_CONTEXT)

    def inverse_transform(self, X):
        return _ENCODE_CALL(self, "inverse_transform", (X,), _ENCODE_CONTEXT)


class SplineTransformer(_PrepBase):
    """Generate B-spline basis features for each feature.

    Follows scikit-learn's ``SplineTransformer``. Each column is expanded into B-splines of ``degree`` on
    ``n_knots`` base knots, extended by ``degree`` knots at each end at the edge spacing (or wrapped, for
    periodic splines). The output is always a dense float32 array.

    Parameters
    ----------
    n_knots : int, default 5
        Number of base knots, at least 2 (``ValueError`` otherwise). Ignored when ``knots`` is an array.
    degree : int, default 3
        Polynomial degree of the splines, from 0 to 7 (``ValueError`` otherwise).
    knots : {'uniform', 'quantile'} or array-like of shape (n_knots, n_features), default 'uniform'
        ``'uniform'`` spaces the knots evenly over the training range, ``'quantile'`` places them at
        numpy's linear percentiles, and an array gives them explicitly (sorted, without duplicates).
    extrapolation : {'constant', 'continue', 'linear', 'periodic', 'error'}, default 'constant'
        Behavior outside the knot range. ``'error'`` makes transform raise ``ValueError``.
        ``'periodic'`` requires ``degree < n_knots``.
    include_bias : bool, default True
        Keep the last spline of each feature; when False it is dropped.
    order : {'C', 'F'}, default 'C'
        Memory order of the output array.
    handle_missing : {'error', 'zeros'}, default 'error'
        ``'error'`` raises ``ValueError`` on NaN; ``'zeros'`` leaves NaN out of the knots and encodes it
        as a block of zeros.
    sparse_output : bool, default False
        Must be False; True raises ``NotImplementedError``.

    Attributes
    ----------
    bsplines_ : list of arrays
        Per feature, the full knot vector of its splines (scikit-learn stores ``BSpline`` objects here).
    ``n_features_in_`` : int
        Number of columns seen in fit.
    n_features_out_ : int
        Number of output columns.
    numeric_mode_ : str
        Numeric mode the estimator was fitted in; transform runs in the same mode.

    Notes
    -----
    ``fit`` and ``fit_transform`` accept ``sample_weight`` (nonnegative), which weights the knot
    placement: the weighted percentile for ``'quantile'``, and the range over rows of nonzero weight for
    ``'uniform'``. Fit needs at least two rows.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> X = np.random.default_rng(0).random((1000, 3), dtype=np.float32)
    >>> Xt = mojolearn.SplineTransformer(n_knots=6, degree=3).fit_transform(X)
    """
    # One native call per public method; the native owner runs the whole
    # lifecycle (bindings/public_lifecycle_owner_door.mojo), so no `_mode` wrappers.
    _mojolearn_native_public = True
    _parameters = ("n_knots", "degree", "knots", "extrapolation", "include_bias", "order", "handle_missing",
                   "sparse_output", "device")
    #: This class takes `device=`: the check builds its other side as the same
    #: estimator on the other device, in this process (`_check_both.on_device`).
    _mojolearn_device = True
    #: The member ABI mark (family 35 Prep, kind 9): model selection and the
    #: meta-estimators run this class through its native member entry
    #: (core/prep_member.mojo).
    _mojolearn_member = (35, 9)
    _EXTRAP = {"constant": 0, "continue": 1, "error": 1, "linear": 2, "periodic": 3}

    #: Output names: `<feature>_sp_<j>`, scikit-learn's (bindings/feature_names_pack.mojo); with it the class
    #: has `set_output`.
    get_feature_names_out = names_rule(SPLINE)

    def __init__(self, n_knots=5, degree=3, *, knots="uniform", extrapolation="constant", include_bias=True,
                 order="C", handle_missing="error", sparse_output=False, device=None):
        self.n_knots = n_knots
        self.degree = degree
        self.knots = knots
        self.extrapolation = extrapolation
        self.include_bias = include_bias
        self.order = order
        self.handle_missing = handle_missing
        self.sparse_output = sparse_output
        self.device = device

    def vendor_used(self):
        """The backend this estimator runs on.

        Returns
        -------
        str
            ``'metal'``, ``'cuda'``, ``'hip'`` or ``'cpu'``, read from the compiled
            binary the estimator uses.
        """
        return _ENCODE_CALL(self, "vendor_used", (), _ENCODE_CONTEXT)

    def numeric_mode_used(self):
        """The numeric mode this estimator runs in.

        Returns
        -------
        str
            ``'identical'`` or ``'fast'``, read from the compiled binary the
            estimator uses, not from the argument it was given.
        """
        return _ENCODE_CALL(self, "numeric_mode_used", (), _ENCODE_CONTEXT)


    #: handle_missing='zeros' takes NaN (its rows' spline features are 0): a
    #: class constant `_sk_validate._nan_rule` reads once per class (was a
    #: `_mojolearn_allows_nan()` method called on every validated call).
    _mojolearn_nan_parameter = ("handle_missing", "zeros")

    def fit(self, X, y=None, sample_weight=None):
        return _ENCODE_CALL(self, "fit", (X, y, sample_weight), _ENCODE_CONTEXT)

    def fit_transform(self, X, y=None, sample_weight=None):
        """Fit to ``X``, then transform ``X``.

        Returns
        -------
        array
            The transformed data.
        """
        return _ENCODE_CALL(self, "fit_transform", (X, y, sample_weight), _ENCODE_CONTEXT)

    def transform(self, X):
        return _ENCODE_CALL(self, "transform", (X,), _ENCODE_CONTEXT)


# ---------------------------------------------------------------- label transformers


# Each public operation is one native call (bindings/prep_labels_native_door.mojo):
# numeric labels run on the device (sort + run scan for classes_, a binary
# search for transform), a numeric label buffer crossing as its raw words, so
# fit_transform is one program; str labels take the native str-label lookup.
class LabelEncoder(_PrepBase):
    """Encode target labels as integers ``0`` to ``n_classes - 1``.

    Follows scikit-learn's ``LabelEncoder``. ``classes_`` are the sorted distinct labels and
    ``transform`` returns each label's index as int32. Numeric and string labels are supported. A label
    not seen in fit raises ``ValueError`` in ``transform`` and ``inverse_transform``.

    Attributes
    ----------
    classes_ : array or list
        Sorted distinct labels: an int64 array for integer labels, a float64 array for real labels,
        otherwise a list.
    numeric_mode_ : str
        Numeric mode at fit time; transform runs in the same mode.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> enc = mojolearn.LabelEncoder().fit(np.array([10, 30, 20, 10]))
    >>> enc.transform(np.array([30, 10]))
    >>> enc.inverse_transform(np.array([0, 2]))
    """
    # One native call per public method; the native owner runs the whole
    # lifecycle (bindings/public_lifecycle_owner_door.mojo), so no `_mode` wrappers.
    _mojolearn_native_public = True
    # scikit-learn tags: transforms a 1-D label vector, not an X matrix
    _sklearn_input_tags = {"one_d_array": True, "two_d_array": False}
    _sklearn_target_tags = {"one_d_labels": True}
    _parameters = ("device",)
    #: This class takes `device=`: the check builds its other side as the same
    #: estimator on the other device, in this process (`_check_both.on_device`).
    _mojolearn_device = True

    # py-out-owed: bindings/prep_labels_native_door.mojo:622 label gathers and checks loop over rows in the door
    def __init__(self, *, device=None):
        self.device = device

    def vendor_used(self):
        """The backend this estimator runs on.

        Returns
        -------
        str
            ``'metal'``, ``'cuda'``, ``'hip'`` or ``'cpu'``, read from the compiled
            binary the estimator uses.
        """
        return _ENCODE_CALL(self, "vendor_used", (), _ENCODE_CONTEXT)

    def numeric_mode_used(self):
        """The numeric mode this estimator runs in.

        Returns
        -------
        str
            ``'identical'`` or ``'fast'``, read from the compiled binary the
            estimator uses, not from the argument it was given.
        """
        return _ENCODE_CALL(self, "numeric_mode_used", (), _ENCODE_CONTEXT)

    def fit(self, y):
        return _ENCODE_CALL(self, "fit", (y,), _ENCODE_CONTEXT)

    def fit_transform(self, y):
        return _ENCODE_CALL(self, "fit_transform", (y,), _ENCODE_CONTEXT)

    def transform(self, y):
        return _ENCODE_CALL(self, "transform", (y,), _ENCODE_CONTEXT)

    def inverse_transform(self, y):
        return _ENCODE_CALL(self, "inverse_transform", (y,), _ENCODE_CONTEXT)


# One native call per public operation (bindings/prep_labels_native_door.mojo):
# numeric labels take the device route, str labels the native lookup.
class LabelBinarizer(_PrepBase):
    """Binarize labels in a one-vs-all fashion.

    Follows scikit-learn's ``LabelBinarizer``. ``transform`` returns an int32 matrix with one column per
    class holding ``pos_label`` for the row's class and ``neg_label`` elsewhere; with two classes it
    returns a single column (positive for the second class), and with one class a single column of
    ``neg_label``. A label not seen in fit becomes a row of ``neg_label``. Numeric and string labels are
    supported.

    A 2-D ``y`` with more than one column and at most two distinct integer values is treated as a
    multilabel indicator, as in scikit-learn: ``classes_`` are the column indices, and each nonzero
    entry becomes ``pos_label`` and each zero ``neg_label``.

    Parameters
    ----------
    neg_label : int, default 0
        Value for negative entries.
    pos_label : int, default 1
        Value for positive entries; must be greater than ``neg_label`` (``ValueError`` otherwise).
    sparse_output : bool, default False
        Must be False; True raises ``NotImplementedError``.

    Attributes
    ----------
    classes_ : array or list
        Class labels.
    y_type_ : str
        ``'binary'``, ``'multiclass'`` or ``'multilabel-indicator'``.
    numeric_mode_ : str
        Numeric mode at fit time; transform runs in the same mode.

    Notes
    -----
    ``inverse_transform(Y, threshold=None)`` takes the largest column for multiclass output and applies
    ``threshold`` (by default halfway between ``neg_label`` and ``pos_label``) for binary and multilabel
    output, as in scikit-learn.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> lb = mojolearn.LabelBinarizer().fit(np.array([1, 2, 6, 4, 2]))
    >>> lb.transform(np.array([1, 6]))
    """
    # One native call per public method; the native owner runs the whole
    # lifecycle (bindings/public_lifecycle_owner_door.mojo), so no `_mode` wrappers.
    _mojolearn_native_public = True
    # scikit-learn tags: transforms a 1-D label vector, not an X matrix
    _sklearn_input_tags = {"one_d_array": True, "two_d_array": False}
    _sklearn_target_tags = {"one_d_labels": True}
    _parameters = ("neg_label", "pos_label", "sparse_output", "device")
    #: This class takes `device=`: the check builds its other side as the same
    #: estimator on the other device, in this process (`_check_both.on_device`).
    _mojolearn_device = True

    # py-out-owed: bindings/prep_labels_native_door.mojo:622 label gathers and checks loop over rows in the door
    def __init__(self, *, neg_label=0, pos_label=1, sparse_output=False, device=None):
        self.neg_label = neg_label
        self.pos_label = pos_label
        self.sparse_output = sparse_output
        self.device = device

    def vendor_used(self):
        """The backend this estimator runs on.

        Returns
        -------
        str
            ``'metal'``, ``'cuda'``, ``'hip'`` or ``'cpu'``, read from the compiled
            binary the estimator uses.
        """
        return _ENCODE_CALL(self, "vendor_used", (), _ENCODE_CONTEXT)

    def numeric_mode_used(self):
        """The numeric mode this estimator runs in.

        Returns
        -------
        str
            ``'identical'`` or ``'fast'``, read from the compiled binary the
            estimator uses, not from the argument it was given.
        """
        return _ENCODE_CALL(self, "numeric_mode_used", (), _ENCODE_CONTEXT)

    def fit(self, y):
        return _ENCODE_CALL(self, "fit", (y,), _ENCODE_CONTEXT)

    def fit_transform(self, y):
        return _ENCODE_CALL(self, "fit_transform", (y,), _ENCODE_CONTEXT)

    def transform(self, y):
        return _ENCODE_CALL(self, "transform", (y,), _ENCODE_CONTEXT)

    def inverse_transform(self, Y, threshold=None):
        return _ENCODE_CALL(self, "inverse_transform", (Y, threshold), _ENCODE_CONTEXT)


# One native call per public operation (bindings/prep_labels_native_door.mojo):
# numeric labels take the device route (a sort, a binary search, a scatter
# of ones), str labels the native lookup.
class MultiLabelBinarizer(_PrepBase):
    """Convert sets of labels to a binary indicator matrix.

    Follows scikit-learn's ``MultiLabelBinarizer``. ``y`` is an iterable of label collections, one per
    sample. ``transform`` returns an int32 matrix with a 1 where the sample has the class. A label not
    seen in fit is ignored (scikit-learn also warns). Numeric and string labels are supported.

    Parameters
    ----------
    classes : array-like, default None
        Class labels in the order of the output columns. None uses the sorted union of all labels in
        fit.
    sparse_output : bool, default False
        Must be False; True raises ``NotImplementedError``.

    Attributes
    ----------
    classes_ : array or list
        Class labels: an int64 array for integer labels, a float64 array for real labels, otherwise a
        list.
    numeric_mode_ : str
        Numeric mode at fit time; transform runs in the same mode.

    Notes
    -----
    ``inverse_transform`` returns a list with one tuple of labels per row.

    Examples
    --------
    >>> import mojolearn
    >>> mlb = mojolearn.MultiLabelBinarizer()
    >>> mlb.fit_transform([[1, 2], [3], [2, 3]])
    """
    # One native call per public method; the native owner runs the whole
    # lifecycle (bindings/public_lifecycle_owner_door.mojo), so no `_mode` wrappers.
    _mojolearn_native_public = True
    # scikit-learn tags: transforms label collections, not an X matrix
    _sklearn_input_tags = {"two_d_array": False}
    _sklearn_target_tags = {"two_d_labels": True}
    _parameters = ("classes", "sparse_output", "device")
    #: This class takes `device=`: the check builds its other side as the same
    #: estimator on the other device, in this process (`_check_both.on_device`).
    _mojolearn_device = True

    # py-out-owed: bindings/prep_labels_native_door.mojo:1324 label rows read and placed by loops in the door
    def __init__(self, *, classes=None, sparse_output=False, device=None):
        self.classes = classes
        self.sparse_output = sparse_output
        self.device = device

    def vendor_used(self):
        """The backend this estimator runs on.

        Returns
        -------
        str
            ``'metal'``, ``'cuda'``, ``'hip'`` or ``'cpu'``, read from the compiled
            binary the estimator uses.
        """
        return _ENCODE_CALL(self, "vendor_used", (), _ENCODE_CONTEXT)

    def numeric_mode_used(self):
        """The numeric mode this estimator runs in.

        Returns
        -------
        str
            ``'identical'`` or ``'fast'``, read from the compiled binary the
            estimator uses, not from the argument it was given.
        """
        return _ENCODE_CALL(self, "numeric_mode_used", (), _ENCODE_CONTEXT)

    def fit(self, y):
        return _ENCODE_CALL(self, "fit", (y,), _ENCODE_CONTEXT)

    def fit_transform(self, y):
        return _ENCODE_CALL(self, "fit_transform", (y,), _ENCODE_CONTEXT)

    def transform(self, y):
        return _ENCODE_CALL(self, "transform", (y,), _ENCODE_CONTEXT)

    def inverse_transform(self, yt):
        return _ENCODE_CALL(self, "inverse_transform", (yt,), _ENCODE_CONTEXT)


# ---------------------------------------------------------------- iterative imputer
class IterativeImputer(_PrepBase):
    """Impute missing values by modeling each feature from the others, round by round.

    Follows scikit-learn's ``IterativeImputer``. Missing entries are first filled by a
    :class:`SimpleImputer` with ``initial_strategy``. Then, for up to ``max_iter`` rounds, each feature
    with missing values is regressed on the other features over its observed rows, and its missing
    entries are replaced by the predictions, clipped to ``[min_value, max_value]``. Fit stops early when
    the largest change in a round falls below ``tol`` times the largest absolute observed value. Input
    and output are float32.

    The default estimator is a Bayesian ridge regression (default priors, at most 300 iterations, tol
    1e-3), as in scikit-learn.

    Parameters
    ----------
    estimator : mojolearn regressor, default None
        A built-in mojolearn regressor, cloned for each step. For example,
        :class:`Ridge`, :class:`BayesianRidge`, :class:`SVR`,
        :class:`GaussianProcessRegressor` or :class:`RandomForestRegressor`.
        User-defined estimators and subclasses raise ``TypeError``.
        None uses the built-in Bayesian ridge regression.
    missing_values : float, default NaN
        Value that marks a missing entry.
    sample_posterior : bool, default False
        Draw each imputed value from the predictive normal distribution, truncated to
        ``[min_value, max_value]``, instead of using its mean. Supported by the
        default estimator and :class:`GaussianProcessRegressor`. Other
        supplied estimators must support predictive standard deviations.
    max_iter : int, default 10
        Maximum number of imputation rounds.
    tol : float, default 1e-3
        Stopping tolerance, relative to the largest absolute observed value.
    n_nearest_features : int, default None
        Number of other features used to predict each feature, drawn without replacement with
        probability proportional to their absolute correlation with it. None uses all of them. Must be an
        int ``>= 1``.
    initial_strategy : {'mean', 'median', 'most_frequent', 'constant'}, default 'mean'
        Strategy of the initial :class:`SimpleImputer`.
    fill_value : float, default None
        Constant for ``initial_strategy='constant'``.
    imputation_order : {'ascending', 'descending', 'roman', 'arabic', 'random'}, default 'ascending'
        Order in which features are imputed in each round: by increasing or decreasing count of missing
        values, left to right, right to left, or a new random permutation each round.
    skip_complete : bool, default False
        Skip features with no missing values in fit.
    min_value : float or array-like of shape (n_features,), default -inf
        Lower bound for imputed values.
    max_value : float or array-like of shape (n_features,), default inf
        Upper bound for imputed values.
    verbose : int, default 0
        Accepted for scikit-learn compatibility.
    random_state : int or None, default None
        Seed for the random order, the feature draws and the posterior samples. None uses seed 0. Draws
        use mojolearn's own generator, so they differ from scikit-learn's for the same seed.
    add_indicator : bool, default False
        Append missing-indicator columns (1.0 where missing), as scikit-learn's ``MissingIndicator``.
    keep_empty_features : bool, default False
        Keep columns that had no observed values in fit (passed to the initial imputer).

    Attributes
    ----------
    initial_imputer_ : SimpleImputer
        Imputer used for the initial fill.
    imputation_sequence_ : list of tuples
        The fitted steps in the order they are applied.
    n_iter_ : int
        Number of rounds run.
    n_features_with_missing_ : int
        Number of features with missing values in fit.
    ``n_features_in_`` : int
        Number of columns seen in fit.
    numeric_mode_ : str
        Numeric mode the estimator was fitted in; transform runs in the same mode.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> X = rng.random((1000, 5), dtype=np.float32)
    >>> X[rng.random(X.shape) < 0.1] = np.nan
    >>> Xt = mojolearn.IterativeImputer(max_iter=5).fit_transform(X)
    """
    # scikit-learn tags, read by `_mode.sklearn_tags`
    _sklearn_input_tags = {"allow_nan": True}
    # The compiled composition owner supplies validation, fitted-state and
    # public output handling. Python decorators must not convert user inputs.
    _mojolearn_native_public = True
    _parameters = ("estimator", "missing_values", "sample_posterior", "max_iter", "tol", "n_nearest_features",
                   "initial_strategy", "fill_value", "imputation_order", "skip_complete", "min_value",
                   "max_value", "verbose", "random_state", "add_indicator", "keep_empty_features", "device")
    #: This class takes `device=`: the check builds its other side as the same
    #: estimator on the other device, in this process (`_check_both.on_device`).
    _mojolearn_device = True

    #: Output names: the kept input names, then the indicators', scikit-learn's
    #: (bindings/feature_names_pack.mojo, the fitted `_keep` and `_indicator`); with it the class has `set_output`.
    get_feature_names_out = names_rule(KEEP_INDICATOR)

    def __init__(self, estimator=None, *, missing_values=float("nan"), sample_posterior=False, max_iter=10,
                 tol=1e-3, n_nearest_features=None, initial_strategy="mean", fill_value=None,
                 imputation_order="ascending", skip_complete=False, min_value=-float("inf"),
                 max_value=float("inf"), verbose=0, random_state=None, add_indicator=False,
                 keep_empty_features=False, device=None):
        self.estimator = estimator
        self.missing_values = missing_values
        self.sample_posterior = sample_posterior
        self.max_iter = max_iter
        self.tol = tol
        self.n_nearest_features = n_nearest_features
        self.initial_strategy = initial_strategy
        self.fill_value = fill_value
        self.imputation_order = imputation_order
        self.skip_complete = skip_complete
        self.min_value = min_value
        self.max_value = max_value
        self.verbose = verbose
        self.random_state = random_state
        self.add_indicator = add_indicator
        self.keep_empty_features = keep_empty_features
        self.device = device

    def vendor_used(self):
        """The backend this estimator runs on.

        Returns
        -------
        str
            ``'metal'``, ``'cuda'``, ``'hip'`` or ``'cpu'``, read from the compiled
            binary the estimator uses.
        """
        return _COMPOSITION_CALL(self, "vendor_used", (), _ENCODE_CONTEXT)

    def numeric_mode_used(self):
        """The numeric mode this estimator runs in.

        Returns
        -------
        str
            ``'identical'`` or ``'fast'``, read from the compiled binary the
            estimator uses, not from the argument it was given.
        """
        return _COMPOSITION_CALL(self, "numeric_mode_used", (), _ENCODE_CONTEXT)

    def fit_transform(self, X, y=None):
        """Fit to ``X``, then impute it.

        Returns
        -------
        array
            ``X`` with its missing entries imputed (plus the indicator columns with ``add_indicator``).
        """
        return _COMPOSITION_CALL(self, "fit_transform", (X, y), _ENCODE_CONTEXT)

    def fit(self, X, y=None):
        return _COMPOSITION_CALL(self, "fit", (X, y), _ENCODE_CONTEXT)

    def transform(self, X):
        return _COMPOSITION_CALL(self, "transform", (X,), _ENCODE_CONTEXT)


def f_classif(X, y, *, device=None):
    """Compute the ANOVA F-value of each feature against the class labels.

    Follows scikit-learn's ``f_classif``. As in scikit-learn, a constant feature (or a single class)
    scores NaN with p-value NaN, and a feature that is constant within every class but not across them
    scores ``+inf`` with p-value 0. Computation is float32.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        Feature matrix.
    y : array-like of shape (n_samples,)
        Class labels.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device, 'cpu' runs on the CPU and
        'gpu' requires a GPU installation. Other values raise ValueError.

    Returns
    -------
    f_statistic : array of shape (n_features,)
        F-value of each feature.
    p_values : array of shape (n_features,)
        p-value of each F-value.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> X = rng.random((1000, 8), dtype=np.float32)
    >>> y = rng.integers(0, 3, 1000)
    >>> F, p = mojolearn.f_classif(X, y)
    """
    return _ENCODE_CALL(None, "f_classif", (X, y, device), _ENCODE_CONTEXT)


def chi2(X, y, *, device=None):
    """Compute chi-squared statistics between each nonnegative feature and the class labels.

    Follows scikit-learn's ``chi2``: the per-class sums of each feature are compared with their
    expected values. ``X`` must be nonnegative (``ValueError`` otherwise). An all-zero feature scores NaN
    with p-value NaN, as in scikit-learn. Computation is float32.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        Nonnegative feature matrix, such as counts or frequencies.
    y : array-like of shape (n_samples,)
        Class labels.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device, 'cpu' runs on the CPU and
        'gpu' requires a GPU installation. Other values raise ValueError.

    Returns
    -------
    chi2 : array of shape (n_features,)
        Chi-squared statistic of each feature.
    p_values : array of shape (n_features,)
        p-value of each statistic.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> X = rng.integers(0, 10, (1000, 8)).astype(np.float32)
    >>> y = rng.integers(0, 2, 1000)
    >>> stat, p = mojolearn.chi2(X, y)
    """
    return _ENCODE_CALL(None, "chi2", (X, y, device), _ENCODE_CONTEXT)


def rank_genes_groups(X, groupby, *, method="t-test", reference="rest", tie_correct=False,
                      corr_method="benjamini-hochberg", device=None, n_genes=None, rankby_abs=False, pts=False,
                      groups="all", **kwds):
    """Rank genes for characterizing groups (marker genes).

    Follows Scanpy's ``tl.rank_genes_groups`` (and Seurat's ``FindMarkers``) on a cells x genes matrix:
    for every gene, each group is tested against the rest of the cells, or against one reference
    group. ``method="wilcoxon"`` is the Wilcoxon rank-sum test with the normal approximation, ties
    taking their average rank; ``method="t-test"`` is Welch's t-test (unequal variances, sample
    variances with one degree of freedom removed); ``method="t-test_overestim_var"`` is Welch's t-test with the
    rest's cell count taken as the group's, Scanpy's choice for overestimating the variance of small groups. The
    p-values are two-sided and are adjusted per
    group over the genes. The log fold change assumes log1p-transformed expression, as Scanpy's:
    ``log2((expm1(mean_group) + 1e-9) / (expm1(mean_rest) + 1e-9))``. Computation is float32; the
    rank sums are exact integers.

    Parameters
    ----------
    X : array-like or CSR matrix of shape (n_cells, n_genes)
        Expression matrix, dense, or sparse in CSR form: any object with ``indptr``, ``indices``,
        ``data`` and ``shape``. Another sparse format raises ValueError; convert it to CSR first.
    groupby : array-like of shape (n_cells,)
        Group label of each cell, such as cluster labels (the values of Scanpy's ``obs[groupby]``
        column; :mod:`mojolearn.adapters.anndata` takes the column name). Groups are ordered
        by sorted label. Every tested group, and the reference group, needs at least two cells.
    method : {'t-test', 'wilcoxon', 't-test_overestim_var', 'logreg'}, default 't-test'
        Statistical test, Scanpy's default ``'t-test'`` unless another is named. ``'logreg'`` is
        Scanpy's: one multinomial :class:`LogisticRegression` fitted on the cells of the tested
        groups, each group scored by its row of ``coef_``. With two tested groups the fit is binary
        and the result has one row, the first group's, scored by ``coef_[0]``, as Scanpy reports it.
        A ``'logreg'`` result has ``"groups"``, ``"names"`` and ``"scores"`` only (no p-values,
        fold changes or ``pts``), takes ``reference='rest'`` only, and ``tie_correct`` and
        ``corr_method`` change nothing for it.
    reference : 'rest' or a group label, default 'rest'
        Compare each group with all other cells (``'rest'``), or with the cells of this group.
        With a reference group, that group has no row in the result.
    tie_correct : bool, default False
        Apply the tie correction to the Wilcoxon variance (Scanpy's ``tie_correct``).
    corr_method : {'benjamini-hochberg', 'bonferroni'}, default 'benjamini-hochberg'
        Multiple-testing correction of the p-values, per group over the genes.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device, 'cpu' runs on the CPU and
        'gpu' requires a GPU installation. Other values raise ValueError.
    n_genes : int or None, default None
        The number of top genes kept in each row of the result (Scanpy's ``n_genes``); None keeps every
        gene. A value above the gene count keeps every gene.
    rankby_abs : bool, default False
        Order each row by the absolute value of the score; the returned scores keep their sign (Scanpy's
        ``rankby_abs``).
    pts : bool, default False
        Also return the fraction of each group's cells with a nonzero value of every gene (``"pts"``)
        and, against the rest, the same fraction over the rest of the cells (``"pts_rest"``), float32
        arrays of shape (n_pts_groups, n_columns of X) in gene (column) order, with their group labels
        as ``"pts_groups"`` (Scanpy's ``pts``). The groups are the result's groups and, with a reference
        group, that group too (Scanpy's ``groups_order``: every group for ``groups='all'``, else the
        listed groups with the reference last unless listed); ``"pts_rest"`` is returned against
        ``'rest'`` only, as Scanpy's.
    groups : 'all' or list, default 'all'
        The group labels to test, as Scanpy's ``groups``: the result has their rows only, in the order
        given (each label once); the rest of a group is still every other cell. With
        ``method='logreg'`` the fit uses only the cells of these groups, as Scanpy's.
    **kwds
        Passed to :class:`LogisticRegression` with ``method='logreg'`` (Scanpy's pass-through), for
        example ``C=0.5`` or ``penalty='l1'``; its own defaults apply otherwise (``max_iter=1000``,
        where scikit-learn's is 100). Its parameter checks and refusals apply. Any keyword with
        another method raises TypeError.

    Returns
    -------
    result : dict
        Scanpy's layout, each row sorted: ``"groups"``, the group labels, one per result row;
        ``"names"``, an int32 array of shape (n_result_groups, n_genes) holding each group's gene
        (column) indices by score descending, a tie going to the lower index; ``"scores"`` and
        ``"logfoldchanges"``, float32 arrays of the same shape in that order, and ``"pvals"`` and ``"pvals_adj"``,
        float64 arrays of that shape (as Scanpy's). ``names[i, :5]`` are group ``i``'s top five markers.

    Raises
    ------
    ValueError
        If ``groupby`` has a different length than ``X`` has rows, fewer than two labels, a tested
        or reference group with fewer than two cells, an unknown ``reference``, ``method`` or ``corr_method``, or
        ``groups`` names a label that is not a group.
    TypeError
        If keyword arguments are given with a method other than ``'logreg'``.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> X = np.log1p(rng.poisson(1.0, (600, 50))).astype(np.float32)
    >>> labels = rng.integers(0, 3, 600)
    >>> res = mojolearn.rank_genes_groups(X, labels, method="wilcoxon")
    >>> res["scores"].shape
    (3, 50)
    """
    return _ENCODE_CALL(None, "rank_genes_groups", (X, groupby, method, reference, tie_correct, corr_method, device,
                                                    n_genes, rankby_abs, pts, groups, kwds), _ENCODE_CONTEXT)


def rankdata(a, method="average", *, axis=None, nan_policy="propagate", device=None):
    """Assign ranks to data, dealing with ties appropriately.

    Follows ``scipy.stats.rankdata``. Ranks begin at 1. With ``axis=None`` the array is flattened (C
    order) and one flat array of ranks is returned; with an integer axis each row (``axis=1`` or ``-1``)
    or each column (``axis=0``) is ranked on its own and the ranks have the shape of `a`. Values compare
    as float32 (``-0.0`` ties ``0.0``), and the ranks are float32 (exact for slices of fewer than 2**23
    values); SciPy returns float64.

    Parameters
    ----------
    a : array-like of shape (n,) or (n_rows, n_cols)
        The values to rank, converted to float32. Arrays of more than two dimensions raise ValueError;
        reshape them so the ranked axis is a row or a column.
    method : {'average', 'min', 'max', 'dense', 'ordinal'}, default 'average'
        How tied values are ranked: ``'average'`` the mean of the ranks they span, ``'min'`` and ``'max'``
        the lowest and highest of those ranks, ``'dense'`` the rank among the distinct values, and
        ``'ordinal'`` distinct ranks in order of appearance.
    axis : int or None, default None
        The axis along which to rank; None ranks the flattened array.
    nan_policy : {'propagate', 'omit', 'raise'}, default 'propagate'
        ``'propagate'``: a ranked row (or the whole array with ``axis=None``) holding a NaN gets NaN for
        every rank. ``'omit'``: NaN values get NaN and the other values are ranked among themselves.
        ``'raise'``: a NaN raises ValueError.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device, 'cpu' runs on the CPU and
        'gpu' requires a GPU installation. Other values raise ValueError.

    Returns
    -------
    ranks : array of float32
        The ranks: shape ``(a.size,)`` for ``axis=None``, else the shape of `a`.

    Examples
    --------
    >>> import mojolearn
    >>> mojolearn.rankdata([0, 2, 3, 2])
    array([1. , 2.5, 4. , 2.5], dtype=float32)
    >>> mojolearn.rankdata([0, 2, 3, 2], method="dense")
    array([1., 2., 3., 2.], dtype=float32)
    """
    return _ENCODE_CALL(None, "rankdata", (a, method, axis, nan_policy, device), _ENCODE_CONTEXT)


def f_regression(X, y, *, center=True, force_finite=True, device=None):
    """Compute the F-statistic of each feature's correlation with a continuous target.

    Follows scikit-learn's ``f_regression``: the F-statistic and p-value of each feature's Pearson
    correlation with ``y``. Computation is float32.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        Feature matrix.
    y : array-like of shape (n_samples,)
        Target values.
    center : bool, default True
        Center ``X`` and ``y`` before computing the correlation.
    force_finite : bool, default True
        Replace non-finite results, as in scikit-learn: a constant feature or target gives F 0 and
        p-value 1, and a perfect correlation gives the largest float32 F and p-value 0. With False, the
        raw NaN and ``+inf`` values are returned.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device, 'cpu' runs on the CPU and
        'gpu' requires a GPU installation. Other values raise ValueError.

    Returns
    -------
    f_statistic : array of shape (n_features,)
        F-statistic of each feature.
    p_values : array of shape (n_features,)
        p-value of each F-statistic.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> X = rng.random((1000, 8), dtype=np.float32)
    >>> y = (2 * X[:, 0] + rng.random(1000)).astype(np.float32)
    >>> F, p = mojolearn.f_regression(X, y)
    """
    return _ENCODE_CALL(None, "f_regression", (X, y, center, force_finite, device), _ENCODE_CONTEXT)


def r_regression(X, y, *, center=True, force_finite=True, device=None):
    """Compute the Pearson correlation of each feature with a continuous target.

    Follows scikit-learn's ``r_regression``. Computation is float32.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        Feature matrix.
    y : array-like of shape (n_samples,)
        Target values.
    center : bool, default True
        Center ``X`` and ``y`` before computing the correlation.
    force_finite : bool, default True
        A constant feature or target gives a correlation of 0; with False it gives NaN.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device, 'cpu' runs on the CPU and
        'gpu' requires a GPU installation. Other values raise ValueError.

    Returns
    -------
    correlation : array of shape (n_features,)
        Pearson correlation of each feature with ``y``.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> X = rng.random((1000, 8), dtype=np.float32)
    >>> y = X[:, 0] + rng.random(1000).astype(np.float32)
    >>> r = mojolearn.r_regression(X, y)
    """
    return _ENCODE_CALL(None, "r_regression", (X, y, center, force_finite, device), _ENCODE_CONTEXT)


class SelectKBest(_SelectorMixin):
    """Select the features with the ``k`` highest scores.

    Follows scikit-learn's ``SelectKBest``. Fit calls ``score_func(X, y)`` and keeps the ``k`` columns
    with the highest scores. NaN scores rank lowest. Among tied scores the later column is kept, as with
    scikit-learn's stable sort. ``score_func`` may be :func:`f_classif`, :func:`chi2`,
    :func:`f_regression`, :func:`r_regression`, :func:`mutual_info_classif` or
    :func:`mutual_info_regression`; any other value raises ``TypeError``.

    Parameters
    ----------
    score_func : function, default f_classif
        One of the scoring functions above, called as ``score_func(X, y)`` with its defaults.
    k : int or 'all', default 10
        Number of columns to keep, ``0 <= k <= n_features`` (``ValueError`` otherwise), or ``'all'``.

    Attributes
    ----------
    scores_ : array of shape (n_features,)
        Score of each column.
    pvalues_ : array of shape (n_features,) or None
        p-value of each column, when ``score_func`` returns them.
    ``n_features_in_`` : int
        Number of columns seen in fit.
    numeric_mode_ : str
        Numeric mode at fit time; transform runs in the same mode.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> X = rng.random((1000, 20), dtype=np.float32)
    >>> y = (X[:, 3] > 0.5).astype(np.int64)
    >>> Xt = mojolearn.SelectKBest(mojolearn.f_classif, k=5).fit_transform(X, y)
    """
    _parameters = ("score_func", "k", "device")
    #: This class takes `device=`: the check builds its other side as the same
    #: estimator on the other device, in this process (`_check_both.on_device`).
    _mojolearn_device = True
    #: The member ABI mark (family 36 Select, kind 1): model selection and the
    #: meta-estimators run this class through its native member entry
    #: (core/select_member.mojo), every score function included.
    _mojolearn_member = (36, 1)

    def __init__(self, score_func=f_classif, *, k=10, device=None):
        self.score_func = score_func
        self.k = k
        self.device = device

    def vendor_used(self):
        """The backend this estimator runs on.

        Returns
        -------
        str
            ``'metal'``, ``'cuda'``, ``'hip'`` or ``'cpu'``, read from the compiled
            binary the estimator uses.
        """
        return _ENCODE_CALL(self, "vendor_used", (), _ENCODE_CONTEXT)

    def numeric_mode_used(self):
        """The numeric mode this estimator runs in.

        Returns
        -------
        str
            ``'identical'`` or ``'fast'``, read from the compiled binary the
            estimator uses, not from the argument it was given.
        """
        return _ENCODE_CALL(self, "numeric_mode_used", (), _ENCODE_CONTEXT)

    def fit(self, X, y=None):
        return _ENCODE_CALL(self, "fit", (X, y), _ENCODE_CONTEXT)

    def fit_transform(self, X, y=None, **fit_params):
        """Fit to ``X`` and ``y``, then keep only the selected columns of ``X``.

        Returns
        -------
        array
            The selected columns, float32.
        """
        return _ENCODE_CALL(self, "fit_transform", (X, y), _ENCODE_CONTEXT)


#: MOJOLEARN_MI_WORK=1: the mutual-information work blocks are device scratch on
#: the FAST tier (read once at import; bindings/prep_select_native_door.mojo).
_MI_WORK = os.environ.get("MOJOLEARN_MI_WORK", "0") == "1"


def mutual_info_classif(X, y, *, discrete_features="auto", n_neighbors=3, copy=True, random_state=None,
                        n_jobs=None, device=None):
    """Estimate the mutual information between each feature and a discrete target.

    Follows scikit-learn's ``mutual_info_classif`` for dense ``X``. Continuous features use the k-nearest
    neighbor estimator of Ross (2014) against the classes; discrete features use the mutual information
    of the contingency table. As in scikit-learn, continuous features are scaled and a small noise is
    added to break ties. Computation is float32.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        Feature matrix.
    y : array-like of shape (n_samples,)
        Class labels.
    discrete_features : 'auto', bool or array-like, default 'auto'
        Which features are discrete: ``'auto'`` (none, for dense ``X``), a bool for all features, a
        boolean mask, or column indices.
    n_neighbors : int, default 3
        Number of neighbors for the continuous estimator, from 1 to 32 (``NotImplementedError``
        otherwise).
    copy : bool, default True
        Accepted for scikit-learn compatibility.
    random_state : int or None, default None
        Seed for the tie-breaking noise. None uses seed 0. The noise uses mojolearn's own generator, so
        results differ slightly from scikit-learn's for the same seed.
    n_jobs : int, default None
        Accepted for scikit-learn compatibility.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device, 'cpu' runs on the CPU and
        'gpu' requires a GPU installation. Other values raise ValueError.

    Returns
    -------
    mi : array of shape (n_features,)
        Estimated mutual information of each feature, in nats.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> X = rng.random((1000, 5), dtype=np.float32)
    >>> y = (X[:, 0] > 0.5).astype(np.int64)
    >>> mi = mojolearn.mutual_info_classif(X, y, random_state=0)
    """
    return _ENCODE_CALL(None, "mutual_info_classif", (X, y, discrete_features, n_neighbors, random_state, device),
                        _ENCODE_CONTEXT)


# Brute-force neighbour scans on the device; the tie-breaking noise is drawn
# from random_state by splitmix64 (sklearn draws numpy's). See bindings/prep_select_native_door.mojo.
def mutual_info_regression(X, y, *, discrete_features="auto", n_neighbors=3, copy=True, random_state=None,
                           n_jobs=None, device=None):
    """Estimate the mutual information between each feature and a continuous target.

    Follows scikit-learn's ``mutual_info_regression`` for dense ``X``. Continuous features use the
    k-nearest neighbor estimator of Kraskov et al. (2004); discrete features use Ross's (2014) estimator
    with the feature's categories as the classes. As in scikit-learn, continuous variables are scaled and
    a small noise is added to break ties. Computation is float32.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        Feature matrix.
    y : array-like of shape (n_samples,)
        Target values.
    discrete_features : 'auto', bool or array-like, default 'auto'
        Which features are discrete: ``'auto'`` (none, for dense ``X``), a bool for all features, a
        boolean mask, or column indices.
    n_neighbors : int, default 3
        Number of neighbors, from 1 to 32 (``NotImplementedError`` otherwise).
    copy : bool, default True
        Accepted for scikit-learn compatibility.
    random_state : int or None, default None
        Seed for the tie-breaking noise. None uses seed 0. The noise uses mojolearn's own generator, so
        results differ slightly from scikit-learn's for the same seed.
    n_jobs : int, default None
        Accepted for scikit-learn compatibility.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device, 'cpu' runs on the CPU and
        'gpu' requires a GPU installation. Other values raise ValueError.

    Returns
    -------
    mi : array of shape (n_features,)
        Estimated mutual information of each feature, in nats.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> X = rng.random((1000, 5), dtype=np.float32)
    >>> y = (X[:, 0] ** 2 + 0.1 * rng.random(1000)).astype(np.float32)
    >>> mi = mojolearn.mutual_info_regression(X, y, random_state=0)
    """
    return _ENCODE_CALL(None, "mutual_info_regression", (X, y, discrete_features, n_neighbors, random_state, device),
                        _ENCODE_CONTEXT)


class RFE(_SelectorMixin):
    """Feature ranking with recursive feature elimination.

    Follows scikit-learn's ``RFE``. The estimator is fitted on the current features, the ``step``
    weakest are removed, and the process repeats until ``n_features_to_select`` remain. Importance is the
    squared ``coef_`` (summed over rows when 2-D) or ``feature_importances_``. Ties are broken by a
    stable sort: of two equally weak columns, the lower index is removed first (scikit-learn leaves the
    order unspecified).

    The estimator is cloned with ``type(estimator)(**estimator.get_params())`` and fitted on float32
    data. ``predict``, ``predict_proba``, ``decision_function`` and ``score`` apply the final estimator
    to the selected columns.

    Parameters
    ----------
    estimator : mojolearn estimator
        A built-in mojolearn estimator whose fit exposes ``coef_`` or
        ``feature_importances_``, such as :class:`Ridge`, :class:`BayesianRidge`
        or :class:`SVR` with a linear kernel. User-defined estimators and
        subclasses raise ``TypeError``.
    n_features_to_select : int or float, default None
        Number of features to keep, or a fraction of them when a float in ``(0, 1)``. None keeps half.
    step : int or float, default 1
        Number of features removed per iteration, or a fraction of the features when a float in
        ``(0, 1)``. Must be greater than 0.
    verbose : int, default 0
        Accepted for scikit-learn compatibility.
    importance_getter : 'auto' or str, default 'auto'
        ``'auto'`` uses ``coef_`` or ``feature_importances_``; a dotted attribute path of the fitted
        estimator picks the importances instead (they are squared).
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device, 'cpu' runs on the CPU and
        'gpu' requires a GPU installation. The estimator is fitted on the same device: its own ``device``
        must be None or the same value. Other values raise ValueError.

    Attributes
    ----------
    estimator_ : object
        Estimator fitted on the selected features.
    n_features_ : int
        Number of selected features.
    support_ : list of bool
        Mask of selected features.
    ranking_ : array of int64
        Rank of each feature; selected features have rank 1.
    ``n_features_in_`` : int
        Number of columns seen in fit.
    numeric_mode_ : str
        Numeric mode at fit time; transform runs in the same mode.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> X = rng.random((1000, 10), dtype=np.float32)
    >>> y = (X[:, 0] + X[:, 1] > 1).astype(np.int64)
    >>> rfe = mojolearn.RFE(mojolearn.LinearDiscriminantAnalysis(), n_features_to_select=3).fit(X, y)
    >>> rfe.support_
    """
    # Native lifecycle handling replaces the inherited Python fit/output
    # wrappers; constructor and parameter setters remain separately audited.
    _mojolearn_native_public = True
    _parameters = ("estimator", "n_features_to_select", "step", "verbose", "importance_getter", "device")
    #: This class takes `device=`: the check builds its other side as the same
    #: estimator on the other device, in this process (`_check_both.on_device`).
    _mojolearn_device = True
    #: Kernel and Permutation SHAP explain this exact class natively: its fitted estimator_'s member over the
    #: support_ columns (bindings/trees_agnostic_native_door.mojo); read from the class's own namespace.
    _mojolearn_explained = "rfe"
    # THE RFE KIND (core/ensemble_member.mojo, lane mf-meta5): RFE as a native member of another
    # meta-estimator, a search, a calibration or an imputer; the kind (classifier or regressor) is its
    # estimator's, chosen by the admission.
    _mojolearn_member = (39, 14)

    def __init__(self, estimator, *, n_features_to_select=None, step=1, verbose=0, importance_getter="auto",
                 device=None):
        self.estimator = estimator
        self.n_features_to_select = n_features_to_select
        self.step = step
        self.verbose = verbose
        self.importance_getter = importance_getter
        self.device = device

    def vendor_used(self):
        """The backend this selector runs on.

        Returns
        -------
        str
            ``'metal'``, ``'cuda'``, ``'hip'`` or ``'cpu'``, read from the compiled
            binary the selector uses.
        """
        # w3-fix-11 (2026-11-25): RFE took `device=` (vd-functions 8d69936402) without this, so
        # `mojolearn.check` (_check_both._route_of) could not tell which binary ran. RFE's owner door
        # answers it from this estimator's device route (bindings/prep_composition_native_door.mojo, kind "rfe",
        # "vendor_used": prep_route_vendor_used), as for IterativeImputer.
        return _COMPOSITION_CALL(self, "vendor_used", (), _ENCODE_CONTEXT)

    def numeric_mode_used(self):
        """The numeric mode this selector runs in.

        Returns
        -------
        str
            ``'identical'`` or ``'fast'``, read from the compiled binary the
            selector uses, not from the argument it was given.
        """
        return _COMPOSITION_CALL(self, "numeric_mode_used", (), _ENCODE_CONTEXT)

    def fit(self, X, y, **fit_params):
        """Fit the selector and final estimator.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training features.
        y : array-like of shape (n_samples,)
            Training targets.
        **fit_params : dict
            Arguments accepted by the estimator's fit, passed to every
            elimination round and the final fit. For example,
            ``sample_weight`` or a forest's ``feature_importances=True``.

        Returns
        -------
        self : RFE
            The fitted selector.
        """
        return _COMPOSITION_CALL(self, "fit", (X, y, fit_params), _ENCODE_CONTEXT)

    def fit_transform(self, X, y=None, **fit_params):
        """Fit to ``X`` and ``y``, then keep the selected columns of ``X``.

        Returns
        -------
        array of shape (n_samples, n_features_)
            The selected columns, float32.
        """
        return _COMPOSITION_CALL(self, "fit_transform", (X, y, fit_params), _ENCODE_CONTEXT)

    def predict(self, X):
        return _COMPOSITION_CALL(self, "predict", (X,), _ENCODE_CONTEXT)

    def transform(self, X):
        """Keep the selected columns of ``X``."""
        return _COMPOSITION_CALL(self, "transform", (X,), _ENCODE_CONTEXT)

    def get_support(self, indices=False):
        """Return the selected feature mask, or its indices when requested."""
        return _COMPOSITION_CALL(self, "get_support", (indices,), _ENCODE_CONTEXT)

    def predict_proba(self, X):
        return _COMPOSITION_CALL(self, "predict_proba", (X,), _ENCODE_CONTEXT)

    def decision_function(self, X):
        return _COMPOSITION_CALL(self, "decision_function", (X,), _ENCODE_CONTEXT)

    def score(self, X, y):
        return _COMPOSITION_CALL(self, "score", (X, y), _ENCODE_CONTEXT)


# Import-time connection; the imputers, discretizer, encoders, SplineTransformer,
# SelectKBest, RFE, the label encoders and the score functions hand each public
# operation off once to Mojo (bindings/prep_owner_native_door.mojo, the family door).
from ._native_prep_encode_bridge import connect as _connect_encode
_ENCODE_CALL, _ENCODE_CONTEXT = _connect_encode(
    {SimpleImputer: "simple_imputer", KBinsDiscretizer: "kbins", OrdinalEncoder: "ordinal",
     OneHotEncoder: "onehot", TargetEncoder: "target", SplineTransformer: "spline", SelectKBest: "select_kbest"},
    _X_PREP2_QSELECT, {f_classif: "f_classif", chi2: "chi2", f_regression: "f_regression", r_regression: "r_regression",
                       mutual_info_classif: "mutual_info_classif", mutual_info_regression: "mutual_info_regression"},
    {LabelEncoder: "label_encoder",
     LabelBinarizer: "label_binarizer",
     MultiLabelBinarizer: "multilabel_binarizer",
     IterativeImputer: "iterative_imputer",
     RFE: "rfe"},
    {"SimpleImputer": SimpleImputer})
# IterativeImputer and RFE hold a member of any family: their public operations
# enter the composition host's door (bindings/prep_composition_native_door.mojo,
# lane host-split-1), resolved once here, with the encode owner's context.
from ._native_prep_encode_bridge import connect_composition as _connect_composition
_COMPOSITION_CALL = _connect_composition()
# RFE and the mutual-information functions (bindings/prep_select_native_door.mojo) run
# their programs on the classifier owner's arena-runner context.
# prep_encode_entry: SelectKBest's mutual_info score functions re-enter the
# encode owner's compiled entry (bindings/prep_encode_native_door.mojo `_select_fit`).
# The classifier owner is imported HERE, after the encode and composition
# connections, so the owners connect in the order the single hub module ran them.
from ._prep_classify import _CLS_CONTEXT  # noqa: E402
_ENCODE_CONTEXT.update(select_context=_CLS_CONTEXT, select_mi_work=_MI_WORK, prep_encode_entry=_ENCODE_CALL)


def _connect_rank_logreg():
    # glue: rank_genes_groups(method='logreg')'s default member (bindings/prep_rank_logreg_door.mojo `_template`
    # reads it; the door clones it natively for every call). Built ONCE by the estimator hub's pass after every
    # constructor is connected, as the trees' default members are (`_native_msel_prep.connect_estimator_defaults`);
    # `_families.DEPENDS` loads the linear model family with this module, so its native member and constructor plan
    # are connected first. merge-wave-9 (2026-11-29): lane ref-gaps-1 built it lazily from the door, a call from
    # compiled code into Python; now the door reads one key and never calls Python.
    if "rank_genes_logreg_template" in _ENCODE_CONTEXT:
        return
    from .linear_model import LogisticRegression
    _ENCODE_CONTEXT["rank_genes_logreg_template"] = LogisticRegression()


# lane ref-gaps-1: rank_genes_groups(method='logreg') runs on the composition host (the LogisticRegression member)
_ENCODE_CONTEXT.update(prep_composition_entry=_COMPOSITION_CALL)
from ._families import after_constructors as _after_constructors  # noqa: E402
_after_constructors(_connect_rank_logreg)
del _after_constructors
