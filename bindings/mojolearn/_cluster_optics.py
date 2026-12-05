# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""OPTICS (bindings/cluster_fit_public_native_pack.mojo).

Its public name is held by `_expansion_cluster.py`, which imports this
module; `_cluster_common.py` holds the base and the family owner.
"""
from ._cluster_common import _NATIVE, _NATIVE_CONTEXT, _XCluster, _enter_cluster_class
from . import _native_family_bridge

# Reference: scikit-learn `cluster/_optics.py`. The n x n distances and the
# core distances are the device's; the ordering loop is the reference's
# sequential one with the lowest index on a reachability tie; the xi and
# dbscan extractions are the reference's.
class OPTICS(_XCluster):
    """OPTICS density-based clustering.

    Follows scikit-learn's ``OPTICS``: it orders the rows by reachability
    and extracts clusters with the 'xi' or 'dbscan' method. The full
    n_samples x n_samples distance matrix is computed, so memory grows with
    the square of the number of rows. Computation is float32 throughout,
    without scikit-learn's rounding of distances to float precision, so
    reachability agrees with scikit-learn's within a tolerance. Like
    scikit-learn's, it has no `predict`.

    Parameters
    ----------
    min_samples : int > 1 or float in (0, 1], default 5
        Neighborhood size for a core point, as a count or as a fraction of
        the number of samples (at least 2).
    max_eps : float, default inf
        Largest neighborhood radius considered.
    metric : str, default 'minkowski'
        One of 'minkowski', 'euclidean', 'l2', 'manhattan', 'cityblock',
        'l1', 'chebyshev', 'infinity', 'cosine' or 'precomputed'. Any other
        metric, including a callable, raises NotImplementedError. With
        'precomputed', `X` is a square distance matrix.
    p : float, default 2
        Power of the Minkowski metric; must be at least 1 (inf gives
        Chebyshev).
    metric_params : dict or None, default None
        Only the key 'p' is read; it overrides `p`.
    cluster_method : {'xi', 'dbscan'}, default 'xi'
        How clusters are extracted from the reachability ordering.
    eps : float or None, default None
        Radius for ``cluster_method='dbscan'``; None means `max_eps`. Must
        not exceed `max_eps`.
    xi : float in [0, 1], default 0.05
        Minimum steepness for ``cluster_method='xi'``.
    predecessor_correction : bool, default True
        Apply scikit-learn's predecessor correction in the xi extraction.
    min_cluster_size : int > 1, float in (0, 1] or None, default None
        Minimum cluster size for the xi method; None means `min_samples`.
    algorithm : str, default 'auto'
        Accepted for scikit-learn compatibility; ignored.
    leaf_size : int, default 30
        Accepted for scikit-learn compatibility; ignored.
    memory : None
        Accepted for scikit-learn compatibility; ignored.
    n_jobs : None
        Accepted for scikit-learn compatibility; ignored.
    numeric_mode : str or None, default None
        Numeric mode for this estimator. None uses the process default (see
        :func:`mojolearn.set_numeric_mode`).

    Attributes
    ----------
    labels_ : Array of shape (n_samples,), int32
        Cluster of each row; -1 marks noise.
    reachability_ : Array of shape (n_samples,), float32
        Reachability distance of each row, indexed by row.
    ordering_ : Array of shape (n_samples,), int32
        Cluster ordering of the rows.
    core_distances_ : Array of shape (n_samples,), float32
        Distance at which each row becomes a core point.
    predecessor_ : Array of shape (n_samples,), int32
        Row from which each row was reached; -1 for none.
    cluster_hierarchy_ : Array of shape (n_clusters, 2), int32
        Start and end positions (in `ordering_`) of each cluster. Set only
        with ``cluster_method='xi'``.
    n_features_in_ : int
        Number of features seen in `fit`.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> X = np.random.default_rng(0).random((500, 4), dtype=np.float32)
    >>> labels = mojolearn.OPTICS(min_samples=10).fit_predict(X)
    """
    # scikit-learn tags, read by `_mode.sklearn_tags`
    _estimator_type = "clusterer"
    #: This class takes `device=`: the check builds its other side as the same
    #: estimator on the other device, in this process (`_check_both.on_device`).
    _mojolearn_device = True
    # A native member that fits and exports its arrays (x_cluster/xcluster_member.mojo kind 3, lane mf-member8).
    # No predict, no coef_ or feature_importances_.
    _mojolearn_member = (25, 3)

    def __init__(self, *, min_samples=5, max_eps=float("inf"), metric="minkowski", p=2,
                 metric_params=None, cluster_method="xi", eps=None, xi=0.05,
                 predecessor_correction=True, min_cluster_size=None, algorithm="auto",
                 leaf_size=30, memory=None, n_jobs=None, numeric_mode=None, device=None):
        return _NATIVE(self, "family_xc_initialize", (None, (min_samples, max_eps, metric, p, metric_params, cluster_method, eps, xi, predecessor_correction, min_cluster_size, algorithm, leaf_size, memory, n_jobs, numeric_mode, device,)), _NATIVE_CONTEXT)

    def fit(self, X, y=None):
        """Compute the reachability ordering of `X` and extract clusters.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training rows, or a square distance matrix with
            ``metric='precomputed'``. Converted to float32; NaN or infinity
            raises ValueError.
        y : ignored
            Present for scikit-learn compatibility.

        Returns
        -------
        self : OPTICS
            The fitted estimator.

        Raises
        ------
        NotImplementedError
            If `metric` is not supported.
        ValueError
            If `cluster_method`, `min_samples`, `min_cluster_size`, `eps`,
            `xi` or `p` is out of range, or a precomputed matrix is not
            square.
        """
        return _NATIVE(self, "family_cfa_optics_fit", (None, X, y), _NATIVE_CONTEXT)

    def fit_predict(self, X, y=None):
        """Fit the model on `X` and return the cluster labels.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training rows, or a square distance matrix with
            ``metric='precomputed'``.
        y : ignored
            Present for scikit-learn compatibility.

        Returns
        -------
        labels : Array of shape (n_samples,), int32
            The fitted `labels_`; -1 marks noise.
        """
        return _NATIVE(self, "family_cfa_optics_fit_predict", (None, X, y), _NATIVE_CONTEXT)


# glue: once at import. The cluster door holds this class's public name and
# the family's fixed tables; imported first, this module imports it, and it
# imports every cluster algorithm module (this one included).
# The fixed table the native fit reads (bindings/cluster_fit_public_native_unpack.mojo):
# OPTICS' metric codes (x_cluster/optics.mojo; minkowski is resolved by its `p`).
_native_family_bridge.tables(
    family_cfa_optics_metrics={"euclidean": 0, "l2": 0, "manhattan": 1, "cityblock": 1, "l1": 1, "chebyshev": 2,
                               "infinity": 2, "cosine": 4, "precomputed": 5},
)
# Fixed fields replaced by the existing native fit owners, for callback-free release.
_enter_cluster_class(OPTICS, ('cluster_hierarchy_', 'core_distances_', 'labels_', 'n_features_in_', 'ordering_', 'predecessor_', 'reachability_'))
from . import _expansion_cluster  # noqa: E402,F401
