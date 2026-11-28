# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""LocalOutlierFactor (bindings/neighbors_local_native_door.mojo).

Its public name is held by `_expansion_neighbors.py`, which imports this
module; `_neighbors_common.py` holds the base and the family owner.
"""
# glue: once at import: the class keeps `mojolearn._expansion_neighbors` as its
# module (`_neighbors_common`).
globals()["__name__"] = __package__ + "._expansion_neighbors"
from ._mode import available_if
from ._neighbors_common import _NATIVE, _NATIVE_CONTEXT, _OP, _XNeighbors, _native_local_method

# ====================================================================== LOF
# Reference: scikit-learn `neighbors/_lof.py` (1.9.0): `fit` (k = min(
# n_neighbors, n_samples - 1), `kneighbors` on the training set without the
# sample itself), `_local_reachability_density`, `negative_outlier_factor_`
# = -mean(lrd[neighbors] / lrd), `offset_` (-1.5 at contamination='auto',
# else the contamination percentile), `score_samples` / `decision_function`
# / `predict` under novelty=True, `fit_predict` under novelty=False.
class LocalOutlierFactor(_XNeighbors):
    """Unsupervised outlier detection by the local outlier factor (LOF).

    Scores each sample by how isolated it is relative to its k nearest
    neighbors, following scikit-learn's ``LocalOutlierFactor``. Neighbor
    searches are exact brute force with the euclidean metric; ties between
    equal distances go to the lower training index, and a duplicate of a
    training row counts as its neighbor. Computation is float32 (scikit-learn
    uses float64).

    With ``novelty=False`` (the default) use :meth:`fit_predict` to label the
    training data. With ``novelty=True`` fit on clean data and call
    :meth:`predict`, :meth:`decision_function` or :meth:`score_samples` on new
    data.

    Parameters
    ----------
    n_neighbors : int, default 20
        Number of neighbors. ``fit`` uses ``min(n_neighbors, n_samples - 1)``.
    algorithm : str, default 'auto'
        Accepted for scikit-learn compatibility; every search is exact brute
        force.
    leaf_size : int, default 30
        Accepted for scikit-learn compatibility; unused.
    metric : str, default 'minkowski'
        ``'euclidean'``, or ``'minkowski'`` with ``p=2``. Any other metric
        raises ``NotImplementedError``.
    p : int, default 2
        Minkowski power; only 2 is supported.
    metric_params : dict or None, default None
        Not supported; a non-empty value raises ``NotImplementedError``.
    contamination : 'auto' or float, default 'auto'
        Expected outlier fraction, in (0, 0.5]. ``'auto'`` sets ``offset_`` to
        -1.5; a float sets it to that percentile of the training scores.
    novelty : bool, default False
        Whether the model scores new data (``predict``, ``decision_function``,
        ``score_samples``) instead of the training data (``fit_predict``).
    n_jobs : int or None, default None
        Accepted for scikit-learn compatibility; unused.
    numeric_mode : {'identical', 'fast'} or None, default None
        Numeric mode for this estimator. None uses
        the process default.

    Attributes
    ----------
    negative_outlier_factor_ : Array of shape (n_samples,)
        Negative LOF of each training sample; lower is more abnormal.
    offset_ : float
        Threshold on the score; samples below it are outliers.
    n_neighbors_ : int
        Number of neighbors actually used.
    n_features_in_ : int
        Number of features seen in ``fit``.
    n_samples_fit_ : int
        Number of training samples.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> X = np.random.default_rng(0).random((1000, 8), dtype=np.float32)
    >>> labels = mojolearn.LocalOutlierFactor(n_neighbors=20).fit_predict(X)
    """
    # scikit-learn tags, read by `_mode.sklearn_tags`
    _estimator_type = "outlier_detector"

    #: This class takes `device=`: its doors take every compiled module from the
    #: estimator's device route, and the check builds its other side as the same
    #: estimator on the other device, in this process (`_check_both.on_device`).
    _mojolearn_device = True
    # Runs as a native member of a meta-estimator: (member family, kind) of
    # core/member_families.mojo (MEMBER_FAMILY_XNEIGHBORS = 12) and core/xneighbors_member.mojo.
    _mojolearn_member = (12, 1)

    def __init__(self, n_neighbors=20, *, algorithm="auto", leaf_size=30, metric="minkowski", p=2,
                 metric_params=None, contamination="auto", novelty=False, n_jobs=None, device=None):
        self.n_neighbors = n_neighbors
        self.algorithm = algorithm
        self.leaf_size = leaf_size
        self.metric = metric
        self.p = p
        self.metric_params = metric_params
        self.contamination = contamination
        self.novelty = novelty
        self.n_jobs = n_jobs
        self.device = device

    @_native_local_method
    def fit(self, X, y=None):
        """Fit the model on the training data.

        Parameters
        ----------
        X : array-like or scipy.sparse matrix of shape (n_samples, n_features)
            Training data; at least 2 samples. Sparse input is densified.
        y : None
            Ignored.

        Returns
        -------
        self : LocalOutlierFactor
            The fitted estimator.
        """
        return _NATIVE(self, _OP.family_xn_loc_lof_fit, (None, X, y), _NATIVE_CONTEXT)

    @available_if(lambda self: not self.novelty)
    @_native_local_method
    def fit_predict(self, X, y=None):
        """Fit the model and label the training samples.

        Available only with ``novelty=False``; otherwise raises
        ``AttributeError``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data.
        y : None
            Ignored.

        Returns
        -------
        labels : Array of shape (n_samples,), int64
            -1 for outliers, 1 for inliers.
        """
        return _NATIVE(self, _OP.family_xn_loc_lof_fit_predict, (None, X, y), _NATIVE_CONTEXT)

    @available_if(lambda self: self.novelty)
    @_native_local_method
    def score_samples(self, X):
        """Negative local outlier factor of new samples.

        Available only with ``novelty=True``; otherwise raises
        ``AttributeError``. Lower scores are more abnormal.

        Parameters
        ----------
        X : array-like of shape (n_queries, n_features)
            New samples.

        Returns
        -------
        scores : Array of shape (n_queries,), float64
        """
        return _NATIVE(self, _OP.family_xn_loc_lof_score_samples, (None, X), _NATIVE_CONTEXT)

    @available_if(lambda self: self.novelty)
    @_native_local_method
    def decision_function(self, X):
        """Shifted outlier score of new samples: ``score_samples(X) - offset_``.

        Available only with ``novelty=True``. Negative values are outliers.

        Parameters
        ----------
        X : array-like of shape (n_queries, n_features)
            New samples.

        Returns
        -------
        scores : Array of shape (n_queries,), float64
        """
        return _NATIVE(self, _OP.family_xn_loc_lof_decision_function, (None, X), _NATIVE_CONTEXT)

    @available_if(lambda self: self.novelty)
    @_native_local_method
    def predict(self, X):
        """Label new samples as inliers or outliers.

        Available only with ``novelty=True``; otherwise raises
        ``AttributeError``.

        Parameters
        ----------
        X : array-like of shape (n_queries, n_features)
            New samples.

        Returns
        -------
        labels : Array of shape (n_queries,), int64
            -1 for outliers, 1 for inliers.
        """
        return _NATIVE(self, _OP.family_xn_loc_lof_predict, (None, X), _NATIVE_CONTEXT)


# glue: once at import. The neighbors door holds this class's public name;
# imported first, this module imports it, and it imports every neighbors
# algorithm module (this one included).
import importlib as _importlib  # noqa: E402
_importlib.import_module(__package__ + "._expansion_neighbors")


