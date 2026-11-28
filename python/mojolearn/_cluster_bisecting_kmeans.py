# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""BisectingKMeans (bindings/cluster_fit_public_native_pack.mojo).

Its public name is held by `_expansion_cluster.py`, which imports this
module; `_cluster_common.py` holds the bases and the family owner.
"""
from ._cluster_common import _NATIVE, _NATIVE_CONTEXT, _XCluster, _CentersMixin, _enter_cluster_class
from ._feature_names import names_rule, PREFIXED

# Reference: scikit-learn `cluster/_bisect_k_means.py`. The 2-means is this
# library's KMeans (cuVS's Lloyd, the kmeans identity lanes' pair).
class BisectingKMeans(_CentersMixin, _XCluster):
    """Bisecting k-means clustering.

    Starting from one cluster, the leaf with the highest score is split in
    two by 2-means, `n_clusters - 1` times. The 2-means step is this
    library's ``KMeans``, so `tol` uses its centroid-shift rule and the
    'random' and 'k-means++' starts are its own; results agree with
    scikit-learn's within a tolerance. Input is converted to float32.

    Parameters
    ----------
    n_clusters : int, default 8
        Number of clusters. Must be between 1 and the number of samples.
    init : {'random', 'k-means++'}, default 'random'
        Start of each 2-means split. Any other value raises
        NotImplementedError.
    n_init : int, default 1
        Number of 2-means restarts per split; the best is kept. Must be at
        least 1.
    random_state : int or None, default None
        Non-negative seed. None means 0, so repeated fits give the same
        result. A NumPy ``RandomState`` is not accepted.
    max_iter : int, default 300
        Maximum iterations of each 2-means.
    verbose : int, default 0
        Accepted for scikit-learn compatibility; nothing is printed.
    tol : float, default 1e-4
        Convergence tolerance of each 2-means, on the centroid shift.
    copy_x : bool, default True
        Accepted for scikit-learn compatibility; `X` is never modified.
    algorithm : {'lloyd', 'elkan'}, default 'lloyd'
        Accepted for scikit-learn compatibility; both run the same Lloyd
        iterations.
    bisecting_strategy : {'biggest_inertia', 'largest_cluster'}, default 'biggest_inertia'
        Which leaf to split next: the one with the largest inertia, or the
        one with the most rows.
    numeric_mode : str or None, default None
        Numeric mode for this estimator. None uses the process default (see
        :func:`mojolearn.set_numeric_mode`).

    Attributes
    ----------
    cluster_centers_ : Array of shape (n_clusters, n_features), float32
        Centers of the leaf clusters.
    labels_ : Array of shape (n_samples,), int32
        Cluster of each training row.
    inertia_ : float
        Sum of squared distances of the training rows to their cluster
        center.
    n_features_in_ : int
        Number of features seen in `fit`.
    tree_nodes_ : Array of shape (n_nodes, 3), int32
        The bisecting tree, root first, one ``(left, right, label)`` row
        per node: an inner node holds its two children's row indices; a
        leaf has ``left == -1`` and holds its cluster label. `predict`
        walks this tree from the root to the nearer child center.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> X = np.random.default_rng(0).random((1000, 8), dtype=np.float32)
    >>> model = mojolearn.BisectingKMeans(n_clusters=4, random_state=0).fit(X)
    >>> labels = model.predict(X)
    """
    # scikit-learn tags, read by `_mode.sklearn_tags`
    _estimator_type = "clusterer"
    #: This class takes `device=`: the check builds its other side as the same
    #: estimator on the other device, in this process (`_check_both.on_device`).
    _mojolearn_device = True
    #: Member ABI family 25 (XCluster), kind 1 (x_cluster/xcluster_member.mojo).
    _mojolearn_member = (25, 1)

    #: Output names `bisectingkmeans0`, ..., one per cluster, scikit-learn's (bindings/feature_names_pack.mojo);
    #: with it the class has `set_output`.
    get_feature_names_out = names_rule(PREFIXED, "cluster_centers_", 0)

    def __init__(self, n_clusters=8, *, init="random", n_init=1, random_state=None, max_iter=300,
                 verbose=0, tol=1e-4, copy_x=True, algorithm="lloyd", bisecting_strategy="biggest_inertia", numeric_mode=None, device=None):
        return _NATIVE(self, "family_xc_initialize", (None, (n_clusters, init, n_init, random_state, max_iter, verbose, tol, copy_x, algorithm, bisecting_strategy, numeric_mode, device,)), _NATIVE_CONTEXT)

    def fit(self, X, y=None, sample_weight=None):
        """Build the bisection tree on `X`.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training rows, converted to float32. NaN or infinity raises
            ValueError.
        y : ignored
            Present for scikit-learn compatibility.
        sample_weight : array-like of shape (n_samples,) or None, default None
            Row weights.

        Returns
        -------
        self : BisectingKMeans
            The fitted estimator.

        Raises
        ------
        NotImplementedError
            If `init` is not 'random' or 'k-means++'.
        ValueError
            If `bisecting_strategy` or `algorithm` is unknown, `n_clusters`
            is outside [1, n_samples], `n_init` is below 1, or `X` contains
            NaN or infinity.
        """
        return _NATIVE(self, "family_cfa_bisect_fit", (None, X, sample_weight, y), _NATIVE_CONTEXT)

    def predict(self, X):
        """Assign each row of `X` to a leaf cluster.

        As in scikit-learn, each row descends the bisection tree, going to
        the nearer child center at each split (the left child on a tie).
        This can differ from the nearest leaf center.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Rows to label, converted to float32.

        Returns
        -------
        labels : Array of shape (n_samples,), int32
            Leaf cluster of each row.

        Raises
        ------
        RuntimeError
            If the model is not fitted.
        """
        return _NATIVE(self, "family_xc_bisect_predict", (None, X), _NATIVE_CONTEXT)


# glue: once at import. The cluster door holds this class's public name and
# the family's fixed tables; imported first, this module imports it, and it
# imports every cluster algorithm module (this one included).
# Fixed fields replaced by the existing native fit owners, for callback-free release.
_enter_cluster_class(BisectingKMeans, ('_tree_centers', 'cluster_centers_', 'inertia_', 'labels_', 'n_features_in_', 'tree_nodes_'))
from . import _expansion_cluster  # noqa: E402,F401
