# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The transformers of the stateless x_prep owner (bindings/prep_stateless_native_door.mojo):
QuantileTransformer, PowerTransformer, Normalizer, PolynomialFeatures, Binarizer, VarianceThreshold,
the selectors' shared transform (`_SelectorMixin`) and the count-data transformers, with the
owner's one import-time connection (every class below is in its kind table).

Moved whole out of `_expansion_prep.py` (lane py-algo-b, 2026-11-28); `_expansion_prep` and the
public names still name these classes.
"""
from ._prep_common import _PrepBase, _native_robust_method
from ._feature_names import names_rule, ONE_TO_ONE, MASKED, POLYNOMIAL

__all__ = ["QuantileTransformer", "PowerTransformer", "Normalizer", "PolynomialFeatures", "Binarizer",
           "VarianceThreshold", "TotalCountNormalizer", "Log1pTransformer", "ClippedStandardScaler",
           "HighlyVariableGenes", "RegressOut", "ArcsinhTransformer"]


class _StatelessFitTransform:
    """The stateless-owner transformers' `fit_transform`: one native call.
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
        return _STATELESS_CALL(self, "fit_transform", (X, y), _STATELESS_CONTEXT)


# ---------------------------------------------------------------- additions: transformers
# Transform is sklearn's two-sided interpolation; 'normal' uses Acklam's
# inverse normal CDF in float32, clipped at sklearn's +-5.1993.
# inverse_transform is sklearn's (norm.cdf as Cephes ndtr in float32 for
# 'normal', then np.interp back onto the quantiles). The subsample is a
# without-replacement draw from random_state by splitmix64.
class QuantileTransformer(_PrepBase):
    """Map each feature to a uniform or normal distribution through its quantiles.

    Follows scikit-learn's ``QuantileTransformer``. Fit computes, per column, numpy's linear percentiles
    of the non-NaN values at ``n_quantiles`` evenly spaced references; transform maps values through
    them by interpolation. NaN values are kept as NaN. Input and output are float32. ``scipy.sparse``
    input is not supported.

    Parameters
    ----------
    n_quantiles : int, default 1000
        Number of quantiles; capped at the number of rows used in fit.
    output_distribution : {'uniform', 'normal'}, default 'uniform'
        Target distribution. ``'normal'`` output is clipped to about ``+-5.2``, as in scikit-learn.
    ignore_implicit_zeros : bool, default False
        Accepted for scikit-learn compatibility (it applies to sparse input only).
    subsample : int or None, default 10000
        Above this many rows, fit uses ``subsample`` rows drawn without replacement. None uses every row.
    random_state : int or None, default None
        Seed for the subsample. None uses seed 0. The draw uses mojolearn's own generator, so the rows
        differ from scikit-learn's for the same seed.
    copy : bool, default True
        Accepted for scikit-learn compatibility; transform always returns a new array.

    Attributes
    ----------
    ``n_quantiles_`` : int
        Number of quantiles used.
    quantiles_ : array of shape (``n_quantiles_``, n_features)
        Quantile values of each column.
    references_ : array of shape (``n_quantiles_``,)
        Quantile levels in ``[0, 1]``.
    ``n_features_in_`` : int
        Number of columns seen in fit.
    numeric_mode_ : str
        Numeric mode the estimator was fitted in; transform runs in the same mode.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> X = np.random.default_rng(0).exponential(size=(1000, 4)).astype(np.float32)
    >>> Xt = mojolearn.QuantileTransformer(output_distribution="normal").fit_transform(X)
    """
    fit_transform = _StatelessFitTransform.fit_transform
    # One native call per public method; the native owner runs the whole
    # lifecycle (bindings/public_lifecycle_owner_door.mojo), so no `_mode` wrappers.
    _mojolearn_native_public = True
    # scikit-learn tags, read by `_mode.sklearn_tags`
    _sklearn_input_tags = {"allow_nan": True}
    _parameters = ("n_quantiles", "output_distribution", "ignore_implicit_zeros", "subsample", "random_state",
                   "copy", "device")
    #: This class takes `device=`: the check builds its other side as the same
    #: estimator on the other device, in this process (`_check_both.on_device`).
    _mojolearn_device = True
    #: The member ABI mark (family 35 Prep, kind 5): model selection and the
    #: meta-estimators run this class through its native member entry
    #: (core/prep_member.mojo).
    _mojolearn_member = (35, 5)

    #: Output names, scikit-learn's (bindings/feature_names_pack.mojo); with it the class has `set_output`.
    get_feature_names_out = names_rule(ONE_TO_ONE)

    def __init__(self, *, n_quantiles=1000, output_distribution="uniform", ignore_implicit_zeros=False,
                 subsample=10_000, random_state=None, copy=True, device=None):
        self.n_quantiles = n_quantiles
        self.output_distribution = output_distribution
        self.ignore_implicit_zeros = ignore_implicit_zeros
        self.subsample = subsample
        self.random_state = random_state
        self.copy = copy
        self.device = device

    def vendor_used(self):
        """The backend this estimator runs on.

        Returns
        -------
        str
            ``'metal'``, ``'cuda'``, ``'hip'`` or ``'cpu'``, read from the compiled
            binary the estimator uses.
        """
        return _STATELESS_CALL(self, "vendor_used", (), _STATELESS_CONTEXT)

    def numeric_mode_used(self):
        """The numeric mode this estimator runs in.

        Returns
        -------
        str
            ``'identical'`` or ``'fast'``, read from the compiled binary the
            estimator uses, not from the argument it was given.
        """
        return _STATELESS_CALL(self, "numeric_mode_used", (), _STATELESS_CONTEXT)

    def fit(self, X, y=None):
        return _STATELESS_CALL(self, "fit", (X, y), _STATELESS_CONTEXT)

    def transform(self, X):
        return _STATELESS_CALL(self, "transform", (X,), _STATELESS_CONTEXT)

    def inverse_transform(self, X):
        return _STATELESS_CALL(self, "inverse_transform", (X,), _STATELESS_CONTEXT)


# Each column's lambda maximizes sklearn's log-likelihood by a fixed-step
# golden-section search over [-8, 8] (sklearn: scipy's Brent from the bracket
# (-2, 2)), float32. inverse_transform is x * scale + mean, then scipy's
# inv_boxcox or sklearn's yeo-johnson inverse as exp(log1p(lambda x) / lambda)
# in float32.
class PowerTransformer(_PrepBase):
    """Apply a power transform per feature to make the data more Gaussian.

    Follows scikit-learn's ``PowerTransformer``. Each column gets the Yeo-Johnson or Box-Cox transform
    with the lambda that maximizes the log-likelihood, then (by default) is standardized to zero mean and
    unit variance. Lambda is searched in ``[-8, 8]``, so fitted lambdas can differ slightly from
    scikit-learn's. NaN values are ignored in fit and kept as NaN. Input and output are float32.

    Parameters
    ----------
    method : {'yeo-johnson', 'box-cox'}, default 'yeo-johnson'
        ``'box-cox'`` requires strictly positive data (``ValueError`` otherwise).
    standardize : bool, default True
        Standardize the transformed columns.
    copy : bool, default True
        Accepted for scikit-learn compatibility; transform always returns a new array.

    Attributes
    ----------
    lambdas_ : array of shape (n_features,)
        Fitted lambda of each column.
    ``n_features_in_`` : int
        Number of columns seen in fit.
    numeric_mode_ : str
        Numeric mode the estimator was fitted in; transform runs in the same mode.

    Notes
    -----
    ``inverse_transform`` undoes the standardization, then the power transform.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> X = np.random.default_rng(0).lognormal(size=(1000, 4)).astype(np.float32)
    >>> Xt = mojolearn.PowerTransformer().fit_transform(X)
    """
    fit_transform = _StatelessFitTransform.fit_transform
    # One native call per public method; the native owner runs the whole
    # lifecycle (bindings/public_lifecycle_owner_door.mojo), so no `_mode` wrappers.
    _mojolearn_native_public = True
    # scikit-learn tags, read by `_mode.sklearn_tags`
    _sklearn_input_tags = {"allow_nan": True}
    _parameters = ("method", "standardize", "copy", "device")
    #: This class takes `device=`: the check builds its other side as the same
    #: estimator on the other device, in this process (`_check_both.on_device`).
    _mojolearn_device = True
    #: The member ABI mark (family 35 Prep, kind 6): model selection and the
    #: meta-estimators run this class through its native member entry
    #: (core/prep_member.mojo).
    _mojolearn_member = (35, 6)

    #: Output names, scikit-learn's (bindings/feature_names_pack.mojo); with it the class has `set_output`.
    get_feature_names_out = names_rule(ONE_TO_ONE)

    def __init__(self, method="yeo-johnson", *, standardize=True, copy=True, device=None):
        self.method = method
        self.standardize = standardize
        self.copy = copy
        self.device = device

    def vendor_used(self):
        """The backend this estimator runs on.

        Returns
        -------
        str
            ``'metal'``, ``'cuda'``, ``'hip'`` or ``'cpu'``, read from the compiled
            binary the estimator uses.
        """
        return _STATELESS_CALL(self, "vendor_used", (), _STATELESS_CONTEXT)

    def numeric_mode_used(self):
        """The numeric mode this estimator runs in.

        Returns
        -------
        str
            ``'identical'`` or ``'fast'``, read from the compiled binary the
            estimator uses, not from the argument it was given.
        """
        return _STATELESS_CALL(self, "numeric_mode_used", (), _STATELESS_CONTEXT)

    def fit(self, X, y=None):
        return _STATELESS_CALL(self, "fit", (X, y), _STATELESS_CONTEXT)

    def transform(self, X):
        return _STATELESS_CALL(self, "transform", (X,), _STATELESS_CONTEXT)

    def inverse_transform(self, X):
        return _STATELESS_CALL(self, "inverse_transform", (X,), _STATELESS_CONTEXT)


# Row norms sum the columns in ascending order.
class Normalizer(_PrepBase):
    """Scale each row to unit norm.

    Follows scikit-learn's ``Normalizer``. Each row is divided by its ``'l1'``, ``'l2'`` or ``'max'``
    norm; a row of zeros is left unchanged. The transformer is stateless: fit only records the number of
    columns. Input and output are float32.

    Parameters
    ----------
    norm : {'l1', 'l2', 'max'}, default 'l2'
        Norm used for each row.
    copy : bool, default True
        Accepted for scikit-learn compatibility; transform always returns a new array.

    Attributes
    ----------
    ``n_features_in_`` : int
        Number of columns seen in fit.
    numeric_mode_ : str
        Numeric mode at fit time; transform runs in the same mode.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> X = np.random.default_rng(0).random((1000, 8), dtype=np.float32)
    >>> Xt = mojolearn.Normalizer(norm="l1").fit_transform(X)
    """
    _parameters = ("norm", "copy", "device")
    #: This class takes `device=`: the check builds its other side as the same
    #: estimator on the other device, in this process (`_check_both.on_device`).
    _mojolearn_device = True
    #: The member ABI mark (family 35 Prep, kind 3): model selection and the
    #: meta-estimators run this class through its native member entry
    #: (core/prep_member.mojo).
    _mojolearn_member = (35, 3)

    #: Output names, scikit-learn's (bindings/feature_names_pack.mojo); with it the class has `set_output`.
    get_feature_names_out = names_rule(ONE_TO_ONE)

    def __init__(self, norm="l2", *, copy=True, device=None):
        self.norm = norm
        self.copy = copy
        self.device = device

    def vendor_used(self):
        """The backend this estimator runs on.

        Returns
        -------
        str
            ``'metal'``, ``'cuda'``, ``'hip'`` or ``'cpu'``, read from the compiled
            binary the estimator uses.
        """
        return _STATELESS_CALL(self, "vendor_used", (), _STATELESS_CONTEXT)

    def numeric_mode_used(self):
        """The numeric mode this estimator runs in.

        Returns
        -------
        str
            ``'identical'`` or ``'fast'``, read from the compiled binary the
            estimator uses, not from the argument it was given.
        """
        return _STATELESS_CALL(self, "numeric_mode_used", (), _STATELESS_CONTEXT)

    @_native_robust_method
    def fit(self, X, y=None):
        return _STATELESS_CALL(self, "fit", (X, y), _STATELESS_CONTEXT)

    @_native_robust_method
    def transform(self, X, copy=None):
        return _STATELESS_CALL(self, "transform", (X,), _STATELESS_CONTEXT)

    @_native_robust_method
    def fit_transform(self, X, y=None, **fit_params):
        """Fit to ``X``, then transform ``X``.

        Returns
        -------
        array
            The transformed data.
        """
        return _STATELESS_CALL(self, "fit_transform", (X, y), _STATELESS_CONTEXT)


# Each output column is the product of its input columns left to right.
class PolynomialFeatures(_PrepBase):
    """Generate polynomial and interaction features.

    Follows scikit-learn's ``PolynomialFeatures``, with the same output column order: the bias column,
    then the products of input columns degree by degree (combinations with replacement, or without when
    ``interaction_only``). Input and output are float32.

    Parameters
    ----------
    degree : int or tuple of (int, int), default 2
        Largest degree, or ``(min_degree, max_degree)``. Negative values or ``min_degree > max_degree``
        raise ``ValueError``.
    interaction_only : bool, default False
        Only products of distinct columns (no powers of one column).
    include_bias : bool, default True
        Include the constant column of ones.
    order : {'C', 'F'}, default 'C'
        Memory order of the output array; ``'F'`` returns the same values column-major.

    Attributes
    ----------
    powers_ : array of shape (``n_output_features_``, ``n_features_in_``)
        Exponent of each input column in each output column.
    ``n_features_in_`` : int
        Number of columns seen in fit.
    ``n_output_features_`` : int
        Number of output columns.
    numeric_mode_ : str
        Numeric mode at fit time; transform runs in the same mode.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> X = np.arange(6, dtype=np.float32).reshape(3, 2)
    >>> mojolearn.PolynomialFeatures(degree=2).fit_transform(X)
    """
    fit_transform = _StatelessFitTransform.fit_transform
    # One native call per public method; the native owner runs the whole
    # lifecycle (bindings/public_lifecycle_owner_door.mojo), so no `_mode` wrappers.
    _mojolearn_native_public = True
    _parameters = ("degree", "interaction_only", "include_bias", "order", "device")
    #: This class takes `device=`: the check builds its other side as the same
    #: estimator on the other device, in this process (`_check_both.on_device`).
    _mojolearn_device = True
    #: The member ABI mark (family 35 Prep, kind 4): model selection and the
    #: meta-estimators run this class through its native member entry
    #: (core/prep_member.mojo).
    _mojolearn_member = (35, 4)

    #: Output names: the power strings, scikit-learn's (bindings/feature_names_pack.mojo); with it the class
    #: has `set_output`.
    get_feature_names_out = names_rule(POLYNOMIAL)

    def __init__(self, degree=2, *, interaction_only=False, include_bias=True, order="C", device=None):
        self.degree = degree
        self.interaction_only = interaction_only
        self.include_bias = include_bias
        self.order = order
        self.device = device

    def vendor_used(self):
        """The backend this estimator runs on.

        Returns
        -------
        str
            ``'metal'``, ``'cuda'``, ``'hip'`` or ``'cpu'``, read from the compiled
            binary the estimator uses.
        """
        return _STATELESS_CALL(self, "vendor_used", (), _STATELESS_CONTEXT)

    def numeric_mode_used(self):
        """The numeric mode this estimator runs in.

        Returns
        -------
        str
            ``'identical'`` or ``'fast'``, read from the compiled binary the
            estimator uses, not from the argument it was given.
        """
        return _STATELESS_CALL(self, "numeric_mode_used", (), _STATELESS_CONTEXT)

    def fit(self, X, y=None):
        return _STATELESS_CALL(self, "fit", (X, y), _STATELESS_CONTEXT)

    def transform(self, X):
        return _STATELESS_CALL(self, "transform", (X,), _STATELESS_CONTEXT)


class Binarizer(_PrepBase):
    """Set feature values to 0 or 1 by a threshold.

    Follows scikit-learn's ``Binarizer``: values greater than ``threshold`` become 1, the others 0; NaN
    is kept. The transformer is stateless: fit only records the number of columns. Input and output are
    float32.

    Parameters
    ----------
    threshold : float, default 0.0
        Values above this become 1.
    copy : bool, default True
        Accepted for scikit-learn compatibility; transform always returns a new array.

    Attributes
    ----------
    ``n_features_in_`` : int
        Number of columns seen in fit.
    numeric_mode_ : str
        Numeric mode at fit time; transform runs in the same mode.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> X = np.array([[-1.0, 0.5], [2.0, 0.0]], dtype=np.float32)
    >>> mojolearn.Binarizer(threshold=0.25).fit_transform(X)
    """
    fit_transform = _StatelessFitTransform.fit_transform
    # One native call per public method; the native owner runs the whole
    # lifecycle (bindings/public_lifecycle_owner_door.mojo), so no `_mode` wrappers.
    _mojolearn_native_public = True
    _parameters = ("threshold", "copy", "device")
    #: This class takes `device=`: the check builds its other side as the same
    #: estimator on the other device, in this process (`_check_both.on_device`).
    _mojolearn_device = True
    #: The member ABI mark (family 35 Prep, kind 2): model selection and the
    #: meta-estimators run this class through its native member entry
    #: (core/prep_member.mojo).
    _mojolearn_member = (35, 2)

    #: Output names, scikit-learn's (bindings/feature_names_pack.mojo); with it the class has `set_output`.
    get_feature_names_out = names_rule(ONE_TO_ONE)

    def __init__(self, *, threshold=0.0, copy=True, device=None):
        self.threshold = threshold
        self.copy = copy
        self.device = device

    def vendor_used(self):
        """The backend this estimator runs on.

        Returns
        -------
        str
            ``'metal'``, ``'cuda'``, ``'hip'`` or ``'cpu'``, read from the compiled
            binary the estimator uses.
        """
        return _STATELESS_CALL(self, "vendor_used", (), _STATELESS_CONTEXT)

    def numeric_mode_used(self):
        """The numeric mode this estimator runs in.

        Returns
        -------
        str
            ``'identical'`` or ``'fast'``, read from the compiled binary the
            estimator uses, not from the argument it was given.
        """
        return _STATELESS_CALL(self, "numeric_mode_used", (), _STATELESS_CONTEXT)

    def fit(self, X, y=None):
        return _STATELESS_CALL(self, "fit", (X, y), _STATELESS_CONTEXT)

    def transform(self, X, copy=None):
        return _STATELESS_CALL(self, "transform", (X,), _STATELESS_CONTEXT)


# ---------------------------------------------------------------- feature selection
class _SelectorMixin(_PrepBase):
    # Every subclass is a one-call native public class: the owner runs the
    # whole lifecycle (bindings/public_lifecycle_owner_door.mojo), so no `_mode` wrappers.
    _mojolearn_native_public = True
    #: Output names: the selected input names, scikit-learn's (bindings/feature_names_pack.mojo, the
    #: fitted `_mask` every selector stores); with it every selector has `set_output`.
    get_feature_names_out = names_rule(MASKED, "_mask")

    def get_support(self, indices=False):
        """Return the selected features.

        Parameters
        ----------
        indices : bool, default False
            Return the indices of the selected columns instead of a boolean mask.

        Returns
        -------
        list
            Boolean mask over the input columns, or the selected column indices.
        """
        return _STATELESS_CALL(self, "get_support", (indices,), _STATELESS_CONTEXT)

    def transform(self, X):
        """Keep only the selected columns of ``X``.

        Raises ``ValueError`` when no column is selected.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Data with the columns seen in fit.

        Returns
        -------
        array of shape (n_samples, n_selected_features)
            The selected columns, float32.
        """
        return _STATELESS_CALL(self, "transform", (X,), _STATELESS_CONTEXT)


# At threshold 0 the variance is min(variance, max - min), so a constant
# column is exactly 0. variance > threshold is compared in binary64 on the
# device (c2_key64, c2_gt).
class VarianceThreshold(_SelectorMixin):
    """Feature selector that removes low-variance features.

    Follows scikit-learn's ``VarianceThreshold``. Fit computes each column's population variance over
    its non-NaN values and keeps the columns whose variance is greater than ``threshold``. With the
    default threshold of 0, a constant column has variance exactly 0 and is removed. Fit raises
    ``ValueError`` when no column passes.

    Parameters
    ----------
    threshold : float, default 0.0
        Columns with variance at or below this are removed.

    Attributes
    ----------
    variances_ : array of shape (n_features,)
        Variance of each column.
    ``n_features_in_`` : int
        Number of columns seen in fit.
    numeric_mode_ : str
        Numeric mode the estimator was fitted in; transform runs in the same mode.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> X = np.array([[0, 2, 0, 3], [0, 1, 4, 3], [0, 1, 1, 3]], dtype=np.float32)
    >>> mojolearn.VarianceThreshold().fit_transform(X)
    """
    # scikit-learn tags, read by `_mode.sklearn_tags`
    _sklearn_input_tags = {"allow_nan": True}
    _parameters = ("threshold", "device")
    #: This class takes `device=`: the check builds its other side as the same
    #: estimator on the other device, in this process (`_check_both.on_device`).
    _mojolearn_device = True
    #: The member ABI mark (family 36 Select, kind 0): model selection and the
    #: meta-estimators run this class through its native member entry
    #: (core/select_member.mojo).
    _mojolearn_member = (36, 0)

    def __init__(self, threshold=0.0, device=None):
        self.threshold = threshold
        self.device = device

    def vendor_used(self):
        """The backend this estimator runs on.

        Returns
        -------
        str
            ``'metal'``, ``'cuda'``, ``'hip'`` or ``'cpu'``, read from the compiled
            binary the estimator uses.
        """
        return _STATELESS_CALL(self, "vendor_used", (), _STATELESS_CONTEXT)

    def numeric_mode_used(self):
        """The numeric mode this estimator runs in.

        Returns
        -------
        str
            ``'identical'`` or ``'fast'``, read from the compiled binary the
            estimator uses, not from the argument it was given.
        """
        return _STATELESS_CALL(self, "numeric_mode_used", (), _STATELESS_CONTEXT)

    def fit(self, X, y=None):
        return _STATELESS_CALL(self, "fit", (X, y), _STATELESS_CONTEXT)

    def fit_transform(self, X, y=None, **fit_params):
        """Fit to ``X``, then keep only the selected columns of ``X``.

        Returns
        -------
        array
            The selected columns, float32.
        """
        return _STATELESS_CALL(self, "fit_transform", (X, y), _STATELESS_CONTEXT)


# ---------------------------------------------------------------- count-data transformers
# Lane sc-prep-1 (2026-11-28): five transformers for counts and skewed positive data. Each public
# method is one native call (bindings/prep_scprep_native_door.mojo through the stateless owner);
# dense and CSR X, a CSR result wherever the arithmetic keeps zeros at zero.
class _CountTransformer(_PrepBase):
    """The shared surface of the count-data transformers."""
    fit_transform = _StatelessFitTransform.fit_transform
    _mojolearn_native_public = True
    _mojolearn_device = True

    def vendor_used(self):
        """The backend this estimator runs on.

        Returns
        -------
        str
            ``'metal'``, ``'cuda'``, ``'hip'`` or ``'cpu'``, read from the compiled
            binary the estimator uses.
        """
        return _STATELESS_CALL(self, "vendor_used", (), _STATELESS_CONTEXT)

    def numeric_mode_used(self):
        """The numeric mode this estimator runs in.

        Returns
        -------
        str
            ``'identical'`` or ``'fast'``, read from the compiled binary the
            estimator uses, not from the argument it was given.
        """
        return _STATELESS_CALL(self, "numeric_mode_used", (), _STATELESS_CONTEXT)

    def fit(self, X, y=None):
        return _STATELESS_CALL(self, "fit", (X, y), _STATELESS_CONTEXT)

    def transform(self, X):
        return _STATELESS_CALL(self, "transform", (X,), _STATELESS_CONTEXT)


class TotalCountNormalizer(_CountTransformer):
    """Scale each row so that its total equals ``target_sum``.

    Each row is divided by its total and multiplied by ``target_sum``: library-size normalization of
    count data such as word counts per document, read counts per sample (bulk RNA, microbiome) or
    counts per cell. The total can be taken over a subset of the columns (``columns``); every column,
    the left-out ones included, is then divided by that total. This is Scanpy's
    ``pp.normalize_total``. A row whose total is zero is left unchanged. Dense and sparse (CSR) input
    are accepted; a sparse input gives a sparse result with the same structure.

    Parameters
    ----------
    target_sum : float or None, default None
        The total every row is scaled to. None takes the median of the positive row totals seen in fit.
    columns : array-like of int or bool, default None
        The columns whose values make up each row's total, as column indices or a boolean mask of
        length ``n_features``. None uses every column.
    exclude_highly_expressed : bool, default False
        Leave out of the totals every column that holds more than ``max_fraction`` of some row's total
        in the data seen in fit (Scanpy's rule; with ``columns``, the fraction is of the subset total).
    max_fraction : float, default 0.05
        The fraction used by ``exclude_highly_expressed``.
    device : str or None, default None
        Where the transformer runs: ``'cpu'``, a GPU, or None for the default device.

    Attributes
    ----------
    target_sum_ : float
        The total each row is scaled to.
    excluded_ : array of shape (``n_features_in_``,)
        1.0 for a column left out of the row totals, 0.0 for a counted one.
    ``n_features_in_`` : int
        Number of columns seen in fit.
    numeric_mode_ : str
        Numeric mode at fit time; transform runs in the same mode.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> X = np.array([[1, 3, 0], [2, 2, 4]], dtype=np.float32)
    >>> mojolearn.TotalCountNormalizer(target_sum=10.0).fit_transform(X)
    """
    _parameters = ("target_sum", "columns", "exclude_highly_expressed", "max_fraction", "device")

    #: Output names: the input names (bindings/feature_names_pack.mojo); with it the class has `set_output`.
    get_feature_names_out = names_rule(ONE_TO_ONE)

    def __init__(self, target_sum=None, *, columns=None, exclude_highly_expressed=False, max_fraction=0.05,
                 device=None):
        self.target_sum = target_sum
        self.columns = columns
        self.exclude_highly_expressed = exclude_highly_expressed
        self.max_fraction = max_fraction
        self.device = device


class Log1pTransformer(_CountTransformer):
    """Apply ``log(1 + x)`` to every value.

    The usual variance-stabilizing step for counts and other skewed non-negative data (Scanpy's
    ``pp.log1p``). Zeros stay zeros, so a sparse (CSR) input gives a sparse result with the same
    structure. The transformer is stateless: fit only records the number of columns.

    Parameters
    ----------
    base : float or None, default None
        The logarithm's base; None is the natural logarithm.
    device : str or None, default None
        Where the transformer runs: ``'cpu'``, a GPU, or None for the default device.

    Attributes
    ----------
    ``n_features_in_`` : int
        Number of columns seen in fit.
    numeric_mode_ : str
        Numeric mode at fit time; transform runs in the same mode.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> X = np.array([[0, 1], [3, 7]], dtype=np.float32)
    >>> mojolearn.Log1pTransformer(base=2).fit_transform(X)
    """
    _parameters = ("base", "device")

    #: Output names: the input names (bindings/feature_names_pack.mojo); with it the class has `set_output`.
    get_feature_names_out = names_rule(ONE_TO_ONE)

    def __init__(self, *, base=None, device=None):
        self.base = base
        self.device = device


class ArcsinhTransformer(_CountTransformer):
    """Apply ``asinh(x / cofactor)`` to every value, the standard cytometry transform.

    Mass cytometry (CyTOF) intensities are usually transformed with cofactor 5 and flow cytometry
    intensities with cofactor 150 (flowCore's ``arcsinhTransform`` with ``b = 1 / cofactor``, as
    CATALYST and FlowSOM use it). The transform is linear near zero and logarithmic for large values,
    and accepts negative values. Zeros stay zeros, so a sparse (CSR) input gives a sparse result with
    the same structure. ``inverse_transform`` returns ``cofactor * sinh(y)``. The transformer is
    stateless: fit only records the number of columns. Computation is float32.

    Parameters
    ----------
    cofactor : float, default 5.0
        Every value is divided by ``cofactor`` before the arcsinh. Must be a finite number above zero.
    device : str or None, default None
        Where the transformer runs: ``'cpu'``, a GPU, or None for the default device.

    Attributes
    ----------
    ``n_features_in_`` : int
        Number of columns seen in fit.
    numeric_mode_ : str
        Numeric mode at fit time; transform runs in the same mode.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> X = np.array([[0, 5, -5], [50, 500, 5000]], dtype=np.float32)
    >>> t = mojolearn.ArcsinhTransformer(cofactor=5.0).fit(X)
    >>> Y = t.transform(X)
    >>> X_back = t.inverse_transform(Y)
    """
    _parameters = ("cofactor", "device")

    #: Output names: the input names (bindings/feature_names_pack.mojo); with it the class has `set_output`.
    get_feature_names_out = names_rule(ONE_TO_ONE)

    def __init__(self, cofactor=5.0, *, device=None):
        self.cofactor = cofactor
        self.device = device

    def inverse_transform(self, X):
        """Undo the transform: ``cofactor * sinh(X)``.

        Parameters
        ----------
        X : array-like or CSR matrix of shape (n_samples, n_features)
            Transformed values.

        Returns
        -------
        array or CSR matrix of shape (n_samples, n_features)
            The values before the transform, sparse when ``X`` is sparse.
        """
        return _STATELESS_CALL(self, "inverse_transform", (X,), _STATELESS_CONTEXT)


class ClippedStandardScaler(_CountTransformer):
    """Standardize each column with its sample standard deviation and clip large values.

    Each value becomes ``(x - mean) / std`` with ``std`` the column's standard deviation with one
    degree of freedom (``ddof=1``; a constant column keeps a scale of one), then values above
    ``max_value`` are set to ``max_value`` (and, when centered, values below ``-max_value`` to
    ``-max_value``). This is Scanpy's ``pp.scale``. With ``zero_center=False`` the values are only
    divided by the deviation, so a sparse (CSR) input gives a sparse result; centering a sparse input
    is refused, because it would make it dense.

    Parameters
    ----------
    zero_center : bool, default True
        Subtract each column's mean before scaling.
    max_value : float or None, default None
        Clip the scaled values at this bound; None does not clip.
    device : str or None, default None
        Where the transformer runs: ``'cpu'``, a GPU, or None for the default device.

    Attributes
    ----------
    mean_ : array of shape (``n_features_in_``,)
        Each column's mean.
    var_ : array of shape (``n_features_in_``,)
        Each column's variance (``ddof=1``).
    scale_ : array of shape (``n_features_in_``,)
        Each column's standard deviation, one for a constant column.
    std_ : array of shape (``n_features_in_``,)
        The same values as ``scale_`` (Scanpy's ``var['std']``).
    n_samples_seen_ : int
        Number of rows seen in fit.
    ``n_features_in_`` : int
        Number of columns seen in fit.
    numeric_mode_ : str
        Numeric mode at fit time; transform runs in the same mode.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> X = np.random.default_rng(0).poisson(2.0, (100, 5)).astype(np.float32)
    >>> mojolearn.ClippedStandardScaler(max_value=10).fit_transform(X)
    """
    _parameters = ("zero_center", "max_value", "device")

    #: Output names: the input names (bindings/feature_names_pack.mojo); with it the class has `set_output`.
    get_feature_names_out = names_rule(ONE_TO_ONE)

    def __init__(self, *, zero_center=True, max_value=None, device=None):
        self.zero_center = zero_center
        self.max_value = max_value
        self.device = device


class HighlyVariableGenes(_CountTransformer):
    """Keep the most variable genes of a single-cell count matrix.

    Scanpy's ``pp.highly_variable_genes`` as a transformer: fit scores every column (gene) by one of
    the Seurat or Cell Ranger recipes and transform keeps the selected columns. Pass the batch of
    each row as ``y`` to score each batch on its own and combine them (Scanpy's ``batch_key``). Dense
    and sparse (CSR) input are accepted; a sparse input gives a sparse result. For a general "keep the
    most variable columns" use ``VarianceThreshold`` or ``SelectKBest``.

    Parameters
    ----------
    flavor : {'seurat', 'cell_ranger', 'seurat_v3'}, default 'seurat'
        ``'seurat'`` and ``'cell_ranger'`` expect log-transformed data and rank genes by their
        dispersion normalized within bins of similar mean; ``'seurat_v3'`` expects raw counts and
        ranks genes by their variance after a loess fit of variance on mean (degree 2, evaluated
        exactly at every gene; Scanpy's scikit-misc ``loess`` interpolates its default surface, so the
        fitted values can differ in their last digits). Scanpy's ``'seurat_v3_paper'`` raises
        ValueError.
    n_top_genes : int or None, default None
        Keep this many genes. For ``'seurat_v3'`` None keeps 2000 (Scanpy's); otherwise None selects
        by the cutoffs.
    min_mean, max_mean, min_disp, max_disp : float, default 0.0125, 3, 0.5, inf
        The cutoffs on the mean and the normalized dispersion when ``n_top_genes`` is None.
    span : float, default 0.3
        The fraction of genes in each local fit of ``'seurat_v3'``.
    n_bins : int, default 20
        The number of mean bins of ``'seurat'``.
    device : str or None, default None
        Where the transformer runs: ``'cpu'``, a GPU, or None for the default device.

    Attributes
    ----------
    highly_variable_ : array of shape (``n_features_in_``,)
        1 for a selected gene, 0 otherwise.
    n_highly_variable_ : int
        The number of selected genes.
    means_ : array of shape (``n_features_in_``,)
        Each gene's mean (``'seurat'``: of the exponentiated data, log1p-transformed).
    dispersions_, dispersions_norm_ : array of shape (``n_features_in_``,)
        The dispersions and normalized dispersions (``'seurat'`` and ``'cell_ranger'``).
    variances_, variances_norm_ : array of shape (``n_features_in_``,)
        The variances and normalized variances (``'seurat_v3'``).
    highly_variable_rank_ : array of shape (``n_features_in_``,)
        The median rank over batches (``'seurat_v3'``).
    highly_variable_nbatches_ : array of shape (``n_features_in_``,) or None
        The number of batches that selected each gene (several batches, or ``'seurat_v3'``).
    ``n_features_in_`` : int
        Number of columns seen in fit.
    numeric_mode_ : str
        Numeric mode at fit time; transform runs in the same mode.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> X = np.random.default_rng(0).poisson(1.0, (500, 200)).astype(np.float32)
    >>> hvg = mojolearn.HighlyVariableGenes(flavor="seurat_v3", n_top_genes=50).fit(X)
    >>> hvg.transform(X).shape
    """
    _parameters = ("flavor", "n_top_genes", "min_mean", "max_mean", "min_disp", "max_disp", "span", "n_bins",
                   "device")

    #: Output names: the selected genes' input names (bindings/feature_names_pack.mojo, the fitted
    #: `highly_variable_` mask); with it the class has `set_output`.
    get_feature_names_out = names_rule(MASKED, "highly_variable_")

    def __init__(self, *, flavor="seurat", n_top_genes=None, min_mean=0.0125, max_mean=3.0, min_disp=0.5,
                 max_disp=float("inf"), span=0.3, n_bins=20, device=None):
        self.flavor = flavor
        self.n_top_genes = n_top_genes
        self.min_mean = min_mean
        self.max_mean = max_mean
        self.min_disp = min_disp
        self.max_disp = max_disp
        self.span = span
        self.n_bins = n_bins
        self.device = device


class RegressOut(_CountTransformer):
    """Remove the part of every column explained by covariates.

    Each column of ``X`` is replaced by the residuals of an ordinary least-squares fit (with an
    intercept) on the covariates, for example the total counts or the fraction of mitochondrial
    reads of each cell (Scanpy's ``pp.regress_out``). The covariates of the rows are passed as ``y``,
    an array of shape (n_samples, n_covariates), to ``fit``, ``fit_transform`` and ``transform``.
    The result is dense; a sparse (CSR) ``X`` is accepted.

    Parameters
    ----------
    device : str or None, default None
        Where the transformer runs: ``'cpu'``, a GPU, or None for the default device.

    Attributes
    ----------
    coef_ : array of shape (n_covariates, ``n_features_in_``)
        Each column's coefficients on the centered and scaled covariates.
    mean_ : array of shape (``n_features_in_``,)
        Each column's mean (the intercept).
    covariate_mean_, covariate_scale_ : array of shape (n_covariates,)
        The covariates' means and standard deviations used to center and scale them.
    n_covariates_ : int
        Number of covariates seen in fit.
    ``n_features_in_`` : int
        Number of columns seen in fit.
    numeric_mode_ : str
        Numeric mode at fit time; transform runs in the same mode.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> C = rng.random((200, 2), dtype=np.float32)
    >>> X = (C @ rng.random((2, 30)) + rng.random((200, 30))).astype(np.float32)
    >>> residuals = mojolearn.RegressOut().fit_transform(X, C)
    """
    _parameters = ("device",)

    #: Output names: the input names (bindings/feature_names_pack.mojo); with it the class has `set_output`.
    get_feature_names_out = names_rule(ONE_TO_ONE)

    def __init__(self, *, device=None):
        self.device = device

    def fit_transform(self, X, y=None, **fit_params):
        """Fit on ``X`` and its covariates ``y``, then return the residuals of ``X``.

        Returns
        -------
        array
            The residuals, shape (n_samples, n_features).
        """
        return _STATELESS_CALL(self, "fit_transform", (X, y), _STATELESS_CONTEXT)

    def transform(self, X, y=None):
        """The residuals of ``X`` given the covariates ``y`` of its rows.

        Returns
        -------
        array
            The residuals, shape (n_samples, n_features).
        """
        return _STATELESS_CALL(self, "transform", (X, y), _STATELESS_CONTEXT)


class Scrublet(_PrepBase):
    """Detect doublets (two cells captured as one) in a single-cell count matrix.

    Scrublet's method (Wolock, Lopez and Klein 2019): doublets are simulated by adding the counts of random pairs
    of observed cells; observed and simulated cells are normalized to the same total count, standardized with the
    observed cells' gene means and deviations, embedded by PCA fitted on the observed cells, and each cell is
    scored by the fraction of simulated doublets among its nearest neighbors. A cell is called a doublet when its
    score exceeds the threshold. This is Scanpy's ``pp.scrublet`` with its default preprocessing.

    Parameters
    ----------
    sim_doublet_ratio : float, default 2.0
        Simulated doublets per observed cell.
    n_neighbors : int or None, default None
        Neighbors per cell before the adjustment for the simulated cells; None takes ``round(0.5 * sqrt(n))``.
    expected_doublet_rate : float, default 0.1
        The fraction of observed cells expected to be doublets.
    stdev_doublet_rate : float, default 0.02
        The uncertainty of ``expected_doublet_rate``, used for the scores' standard errors.
    n_prin_comps : int, default 30
        PCA components of the embedding.
    gene_mask : array-like of bool or None, default None
        The genes used for the embedding, for example the highly variable genes; None uses every gene.
    log_transform : bool, default False
        Take ``log10(1 + x)`` of the normalized counts before standardizing.
    threshold : float or None, default None
        The score above which a cell is called a doublet; None finds it automatically as the minimum between the
        two modes of the simulated doublets' score histogram.
    random_state : int, default 0
        Seed of the doublet simulation.
    device : str or None, default None
        Where the detector runs: ``'cpu'``, a GPU, or None for the default device.

    Attributes
    ----------
    doublet_scores_ : array of shape (n_samples,)
        Each observed cell's doublet score.
    doublet_errors_ : array of shape (n_samples,)
        The scores' standard errors.
    predicted_doublets_ : array of shape (n_samples,)
        1 for a cell called a doublet, 0 otherwise.
    z_scores_ : array of shape (n_samples,)
        ``(doublet_scores_ - threshold_) / doublet_errors_``.
    threshold_ : float
        The threshold used.
    doublet_scores_sim_, doublet_errors_sim_ : array of shape (n_simulated,)
        The simulated doublets' scores and their standard errors.
    doublet_parents_ : array of shape (n_simulated, 2)
        The two observed cells each simulated doublet was made from.
    detected_doublet_rate_ : float
        The fraction of observed cells called doublets.
    detectable_doublet_fraction_ : float
        The fraction of simulated doublets above the threshold.
    overall_doublet_rate_ : float or None
        ``detected_doublet_rate_ / detectable_doublet_fraction_`` (None when no simulated doublet is above the
        threshold).
    n_neighbors_ : int
        The neighbor count before the adjustment.
    ``n_features_in_`` : int
        Number of genes seen in fit.
    numeric_mode_ : str
        Numeric mode at fit time.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> X = np.random.default_rng(0).poisson(1.0, (600, 100)).astype(np.float32)
    >>> detector = mojolearn.Scrublet(n_prin_comps=10).fit(X)
    >>> detector.doublet_scores_.shape
    """
    _mojolearn_native_public = True
    _mojolearn_device = True
    _parameters = ("sim_doublet_ratio", "n_neighbors", "expected_doublet_rate", "stdev_doublet_rate",
                   "n_prin_comps", "gene_mask", "log_transform", "threshold", "random_state", "device")

    def __init__(self, *, sim_doublet_ratio=2.0, n_neighbors=None, expected_doublet_rate=0.1,
                 stdev_doublet_rate=0.02, n_prin_comps=30, gene_mask=None, log_transform=False, threshold=None,
                 random_state=0, device=None):
        self.sim_doublet_ratio = sim_doublet_ratio
        self.n_neighbors = n_neighbors
        self.expected_doublet_rate = expected_doublet_rate
        self.stdev_doublet_rate = stdev_doublet_rate
        self.n_prin_comps = n_prin_comps
        self.gene_mask = gene_mask
        self.log_transform = log_transform
        self.threshold = threshold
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
        return _STATELESS_CALL(self, "vendor_used", (), _STATELESS_CONTEXT)

    def numeric_mode_used(self):
        """The numeric mode this estimator runs in.

        Returns
        -------
        str
            ``'identical'`` or ``'fast'``, read from the compiled binary the
            estimator uses, not from the argument it was given.
        """
        return _STATELESS_CALL(self, "numeric_mode_used", (), _STATELESS_CONTEXT)

    def fit(self, X, y=None):
        """Score every cell of ``X`` (cells x genes, raw counts, dense or CSR) and call the doublets.

        Returns
        -------
        Scrublet
            The fitted detector.
        """
        return _STATELESS_CALL(self, "fit", (X, y), _STATELESS_CONTEXT)

    def fit_predict(self, X, y=None):
        """Fit on ``X`` and return ``predicted_doublets_``.

        Returns
        -------
        array of shape (n_samples,)
            1 for a cell called a doublet, 0 otherwise.
        """
        # one native call: the door's fitting operation that returns a result (bindings/prep_scprep_native_door.mojo)
        return _STATELESS_CALL(self, "fit_transform", (X, y), _STATELESS_CONTEXT)


# Import-time connection; Binarizer, Normalizer and PolynomialFeatures hand
# each public operation off once to Mojo (bindings/prep_stateless_native_door.mojo).
from ._native_prep_stateless_bridge import connect as _connect_stateless
_STATELESS_CALL, _STATELESS_CONTEXT = _connect_stateless(
    {Binarizer: "binarizer", Normalizer: "normalizer", PolynomialFeatures: "polynomial",
     VarianceThreshold: "variance_threshold", _SelectorMixin: "selector", QuantileTransformer: "quantile",
     PowerTransformer: "power",
     # lane sc-prep-1 (bindings/prep_scprep_native_door.mojo)
     TotalCountNormalizer: "sc_rowtotal", Log1pTransformer: "sc_log", ClippedStandardScaler: "sc_scale",
     HighlyVariableGenes: "sc_hvg", RegressOut: "sc_regress",
     # lane sc-scrublet-1 (the same door; its PCA and k-NN tables are connected by `_prep_scrublet`)
     Scrublet: "sc_scrublet",
     # lane sc-cyto-1 (the same door; kind tested after every older one)
     ArcsinhTransformer: "sc_asinh"})
