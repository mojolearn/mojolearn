# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""MiniBatchKMeans (bindings/cluster_fit_public_native_pack.mojo).

Its public name is held by `_expansion_cluster.py`, which imports this
module; `_cluster_common.py` holds the bases and the family owner.
"""
from ._cluster_common import _NATIVE, _NATIVE_CONTEXT, _XCluster, _CentersMixin, _enter_cluster_class
from ._feature_names import names_rule, PREFIXED
from . import _native_family_bridge

# Reference: scikit-learn `cluster/_kmeans.py` (MiniBatchKMeans),
# `_k_means_minibatch.pyx::update_center_dense`. The batch assignment runs on
# the device; the batch draws, the center update in scikit-learn's order, the
# random reassignment of low-count centers and the early stop (exponentially
# weighted batch inertia, `max_no_improvement`, `tol`) run in the binding's
# fit loop. The batch
# order comes from `random_state` through the lane's splitmix64 stream, not
# NumPy's Mersenne Twister. A callable init is refused before it is called
# (bindings/cluster_fit_public_native_unpack.mojo `_init_array`); an array
# of starting centers is the native alternative; see
# x_cluster/NOT_IMPLEMENTED.tsv.
class MiniBatchKMeans(_CentersMixin, _XCluster):
    """Mini-batch k-means clustering.

    Follows scikit-learn's ``MiniBatchKMeans``: each step assigns a random
    batch of rows to the nearest center and moves the centers, low-count
    centers are randomly reassigned, and the fit stops early on the
    smoothed batch inertia. Batches are drawn from this library's own seeded
    random stream rather than NumPy's, so results agree with scikit-learn's
    within a tolerance, not bit for bit. Input is converted to float32.

    Parameters
    ----------
    n_clusters : int, default 8
        Number of clusters. Must be between 1 and the number of samples.
    init : {'k-means++', 'random'} or array-like, default 'k-means++'
        How the centers start. 'k-means++' is greedy k-means++, as in
        scikit-learn. 'random' picks `n_clusters` distinct rows of the init
        sample, drawn by weight. An array of shape (n_clusters, n_features)
        gives the starting centers. A callable raises ``TypeError`` before it
        is called; compute the centers first and pass them as an array.
    max_iter : int, default 100
        Maximum number of passes over the data.
    batch_size : int, default 1024
        Rows per mini-batch.
    verbose : int, default 0
        Accepted for scikit-learn compatibility; nothing is printed.
    compute_labels : bool, default True
        Accepted for scikit-learn compatibility; `labels_` is always
        computed.
    random_state : int or None, default None
        Non-negative seed for the batch draws and initialization. None
        means 0, so repeated fits give the same result. A NumPy
        ``RandomState`` is not accepted.
    tol : float, default 0.0
        Early-stop tolerance on center movement, as in scikit-learn.
    max_no_improvement : int or None, default 10
        Stop after this many steps without improvement of the smoothed batch
        inertia. None disables this early stop.
    init_size : int or None, default None
        Number of rows used for initialization. None uses scikit-learn's
        rule (3 * batch_size, at least 3 * n_clusters, at most n_samples).
    n_init : int or 'auto', default 'auto'
        Number of initializations; the best one is kept. 'auto' means 3 for
        ``init='random'`` and 1 otherwise.
    reassignment_ratio : float, default 0.01
        Controls how often low-count centers are reassigned, as in
        scikit-learn.
    numeric_mode : str or None, default None
        Numeric mode for this estimator. None uses the process default (see
        :func:`mojolearn.set_numeric_mode`).

    Attributes
    ----------
    cluster_centers_ : Array of shape (n_clusters, n_features), float32
        Cluster centers.
    counts_ : Array of shape (n_clusters,), float32
        Weighted number of rows assigned to each center over the fit.
    labels_ : Array of shape (n_samples,), int32
        Cluster of each training row.
    inertia_ : float
        Sum of squared distances of the training rows to their nearest
        center.
    n_steps_ : int
        Number of mini-batch steps run.
    n_iter_ : int
        Number of passes over the data.
    fit_loop_ : tuple of (int, float)
        The number of iterations the last fit ran (mini-batch steps, as
        `n_steps_`) and the time in milliseconds its iteration loop took,
        from the start of the first step to the end of the last.
    n_features_in_ : int
        Number of features seen in `fit`.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> X = np.random.default_rng(0).random((1000, 8), dtype=np.float32)
    >>> model = mojolearn.MiniBatchKMeans(n_clusters=4, random_state=0).fit(X)
    >>> labels = model.predict(X)
    """
    # scikit-learn tags, read by `_mode.sklearn_tags`
    _estimator_type = "clusterer"
    #: This class takes `device=`: the check builds its other side as the same
    #: estimator on the other device, in this process (`_check_both.on_device`).
    _mojolearn_device = True
    #: Member ABI family 25 (XCluster), kind 0 (x_cluster/xcluster_member.mojo).
    _mojolearn_member = (25, 0)

    #: Output names `minibatchkmeans0`, ..., one per cluster, scikit-learn's (bindings/feature_names_pack.mojo);
    #: with it the class has `set_output`.
    get_feature_names_out = names_rule(PREFIXED, "cluster_centers_", 0)

    def __init__(self, n_clusters=8, *, init="k-means++", max_iter=100, batch_size=1024,
                 verbose=0, compute_labels=True, random_state=None, tol=0.0,
                 max_no_improvement=10, init_size=None, n_init="auto", reassignment_ratio=0.01, numeric_mode=None, device=None):
        return _NATIVE(self, "family_xc_initialize", (None, (n_clusters, init, max_iter, batch_size, verbose, compute_labels, random_state, tol, max_no_improvement, init_size, n_init, reassignment_ratio, numeric_mode, device,)), _NATIVE_CONTEXT)

    def fit(self, X, y=None, sample_weight=None):
        """Fit the centers on `X`.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training rows, converted to float32. NaN or infinity raises
            ValueError.
        y : ignored
            Present for scikit-learn compatibility.
        sample_weight : array-like of shape (n_samples,) or None, default None
            Row weights. As in scikit-learn, they weight the k-means++
            potentials, the init scoring and the batch draws.

        Returns
        -------
        self : MiniBatchKMeans
            The fitted estimator.

        Raises
        ------
        ValueError
            If `n_clusters` is outside [1, n_samples], `init` is an unknown
            string or an array of the wrong shape, `n_init` is below 1, or
            `X` contains NaN or infinity.
        """
        return _NATIVE(self, "family_cfa_mbk_fit", (None, X, sample_weight, y), _NATIVE_CONTEXT)


    def partial_fit(self, X, y=None, sample_weight=None):
        """Run one mini-batch step on all of `X`.

        As in scikit-learn, the first call initializes the centers from
        `init_size` rows of `X` using `init`. Later calls continue from the
        current centers (including those of an earlier `fit`); the random
        stream and the reassignment counter carry over between calls.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Rows for this step, converted to float32.
        y : ignored
            Present for scikit-learn compatibility.
        sample_weight : array-like of shape (n_samples,) or None, default None
            Row weights.

        Returns
        -------
        self : MiniBatchKMeans
            The updated estimator. `labels_` and `inertia_` describe this
            batch.

        Raises
        ------
        ValueError
            If `X` has a different number of features than earlier calls,
            or on the first call if `n_clusters` exceeds the number of rows
            or `init` is invalid.
        """
        return _NATIVE(self, "family_cfa_mbk_partial_fit", (None, X, sample_weight, y), _NATIVE_CONTEXT)


# glue: once at import. The cluster door holds this class's public name and
# the family's fixed tables; imported first, this module imports it, and it
# imports every cluster algorithm module (this one included).
# The fixed table the native fits read (bindings/cluster_fit_public_native_pack.mojo):
# the class whose centers fit_predict/fit_transform fit.
_native_family_bridge.tables(family_cfa_minibatch=MiniBatchKMeans)
# Fixed fields replaced by the existing native fit owners, for callback-free release.
_enter_cluster_class(MiniBatchKMeans, ('_partial_batch', '_partial_init', '_partial_state', 'cluster_centers_', 'counts_', 'inertia_', 'labels_', 'n_features_in_', 'n_iter_', 'n_steps_'))
from . import _expansion_cluster  # noqa: E402,F401
