# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""KNNImputer (bindings/neighbors_local_native_door.mojo).

Its public name is held by `_expansion_neighbors.py` (and `impute.py`),
which imports this module; `_neighbors_common.py` holds the base and the
family owner.
"""
# glue: once at import: the class keeps `mojolearn._expansion_neighbors` as its
# module (`_neighbors_common`).
globals()["__name__"] = __package__ + "._expansion_neighbors"
from ._neighbors_common import _NATIVE, _NATIVE_CONTEXT, _OP, _XNeighbors, _native_local_method

# ====================================================================== KNNImputer
# Reference: scikit-learn `impute/_knn.py` (1.9.0): nan_euclidean distances
# to the fit rows, donors = fit rows where the column is present, the k
# nearest (ties: the lower row index), 'uniform' or 'distance' weights,
# the masked column mean when no donor has a finite distance, all-missing
# columns dropped (or zero with keep_empty_features), `add_indicator`,
# `get_feature_names_out`. A numeric missing_values other than NaN is
# replaced by NaN before the Mojo call (an exact equality test). Callable
# metrics and weights are refused (a user arithmetic outside the pinned items).
class KNNImputer(_XNeighbors):
    """Imputation of missing values by k nearest neighbors.

    Fills each missing value from the ``n_neighbors`` nearest training rows
    that have that feature, using NaN-aware euclidean distances, following
    scikit-learn's ``KNNImputer``. Distance ties go to the lower row index.
    When no donor is at a finite distance, the training column mean is used.
    Features that are entirely missing at ``fit`` are dropped from the output
    (or set to zero with ``keep_empty_features=True``). Computation is
    float32.

    Parameters
    ----------
    missing_values : float, default nan
        Value marking a missing entry: NaN or another number. Strings,
        None and booleans raise ``NotImplementedError``.
    n_neighbors : int, default 5
        Number of donor neighbors; at least 1.
    weights : {'uniform', 'distance'}, default 'uniform'
        Donor weighting: equal, or by inverse distance. Callables raise
        ``NotImplementedError``.
    metric : {'nan_euclidean'}, default 'nan_euclidean'
        Distance; any other value raises ``NotImplementedError``.
    copy : bool, default True
        Accepted for scikit-learn compatibility; the output is always a new
        array.
    add_indicator : bool, default False
        Append a 0/1 indicator column for each feature that had missing
        values at ``fit``.
    keep_empty_features : bool, default False
        Keep features that are entirely missing at ``fit``, imputed as zero.
    numeric_mode : {'identical', 'fast'} or None, default None
        Numeric mode for this estimator. None uses
        the process default.

    Attributes
    ----------
    n_features_in_ : int
        Number of features seen in ``fit``.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> X = np.random.default_rng(0).random((1000, 8), dtype=np.float32)
    >>> X[::7, 3] = np.nan
    >>> X_filled = mojolearn.KNNImputer(n_neighbors=5).fit_transform(X)
    """
    # scikit-learn tags, read by `_mode.sklearn_tags`
    _sklearn_input_tags = {"allow_nan": True}

    #: This class takes `device=`: its doors take every compiled module from the
    #: estimator's device route, and the check builds its other side as the same
    #: estimator on the other device, in this process (`_check_both.on_device`).
    _mojolearn_device = True

    # Runs as a native member of a meta-estimator: (member family, kind) of
    # core/member_families.mojo (MEMBER_FAMILY_XNEIGHBORS = 12) and core/xneighbors_member.mojo.
    _mojolearn_member = (12, 9)

    def __init__(self, *, missing_values=float("nan"), n_neighbors=5, weights="uniform",
                 metric="nan_euclidean", copy=True, add_indicator=False, keep_empty_features=False, device=None):
        self.missing_values = missing_values
        self.n_neighbors = n_neighbors
        self.weights = weights
        self.metric = metric
        self.copy = copy
        self.add_indicator = add_indicator
        self.keep_empty_features = keep_empty_features
        self.device = device

    @_native_local_method
    def fit(self, X, y=None):
        """Store the training data used as donors.

        Parameters
        ----------
        X : array-like or scipy.sparse matrix of shape (n_samples, n_features)
            Training data, with missing values marked by ``missing_values``.
            A float32 C-order array is kept by reference, not copied: after
            changing it in place, call `fit` again.
        y : None
            Ignored.

        Returns
        -------
        self : KNNImputer
            The fitted imputer.
        """
        return _NATIVE(self, _OP.family_xn_loc_imp_fit, (None, X, y), _NATIVE_CONTEXT)

    @_native_local_method
    def transform(self, X):
        """Impute the missing values of X.

        Parameters
        ----------
        X : array-like or scipy.sparse matrix of shape (n_samples, n_features)
            Data to impute; the number of features must match ``fit``
            (``ValueError`` otherwise).

        Returns
        -------
        X_imputed : Array of shape (n_samples, n_features_out), float32
            Imputed data, without the features that were entirely missing at
            ``fit`` (unless ``keep_empty_features``), followed by the indicator
            columns when ``add_indicator`` is True.
        """
        return _NATIVE(self, _OP.family_xn_loc_imp_transform, (None, X), _NATIVE_CONTEXT)

    @_native_local_method
    def fit_transform(self, X, y=None):
        """Fit to X, then impute X: ``fit(X).transform(X)``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Data with missing values.
        y : None
            Ignored.

        Returns
        -------
        X_imputed : Array of shape (n_samples, n_features_out), float32
        """
        return _NATIVE(self, _OP.family_xn_loc_imp_fit_transform, (None, X, y), _NATIVE_CONTEXT)

    def get_feature_names_out(self, input_features=None):
        """Output feature names.

        The kept input names, followed by ``missingindicator_<name>`` for each
        indicator column when ``add_indicator`` is True.

        Parameters
        ----------
        input_features : list of str or None, default None
            Input feature names; None means ``x0``, ``x1``, ... Its length must
            equal ``n_features_in_`` (``ValueError`` otherwise).

        Returns
        -------
        names : list of str
        """
        return _NATIVE(self, _OP.family_xn_names_imputer, (input_features,), _NATIVE_CONTEXT)


# glue: once at import. The neighbors door holds this class's public name;
# imported first, this module imports it, and it imports every neighbors
# algorithm module (this one included).
import importlib as _importlib  # noqa: E402
_importlib.import_module(__package__ + "._expansion_neighbors")


