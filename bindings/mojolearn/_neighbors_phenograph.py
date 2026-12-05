# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""PhenoGraph clustering (x_neighbors/graph_par.mojo through the family owner).

Its public name is held by `_expansion_neighbors.py`, which imports this
module; `_neighbors_common.py` holds the base and the family owner.
"""
from ._neighbors_common import _NATIVE, _NATIVE_CONTEXT, _OP, _XNeighbors

# ====================================================================== PhenoGraph
# Reference: Levine et al. 2015 ("Data-driven phenotypic dissection of AML
# reveals progenitor-like cells that correlate with prognosis"), the dpeerlab
# `phenograph` package's `cluster` (find_neighbors, jaccard_kernel, the prune
# / average symmetrization, sort_by_size). The exact euclidean kNN with the
# query left out (x_neighbors `knn_sq_tiled`), the Jaccard graph and its
# symmetrization as one parallel item per row (graph_par.mojo `ph_row_item`),
# then this package's Louvain or Leiden on the CSR and the size numbering
# with the min_cluster_size cut (`sr_cut_drive`). The same bits on every
# device in `identical`; the partition can differ from phenograph's (its
# Louvain is a randomized C++ binary, its Leiden leidenalg's random queue).
class PhenoGraph(_XNeighbors):
    """PhenoGraph clustering of single-cell or cytometry data.

    Follows the ``phenograph`` package's ``cluster`` (Levine et al., 2015):
    each sample's ``k`` nearest neighbors, an edge from every sample to each
    of its neighbors weighted by the Jaccard index of their two neighbor
    lists, the graph made symmetric, then Louvain or Leiden community
    detection on it. Communities are numbered by size, the largest 0, and
    the samples of a community of ``min_cluster_size`` samples or fewer
    are labelled -1 (what phenograph's ``sort_by_size`` does). The data is a dense array of shape (n_samples, n_features);
    a precomputed kNN graph is a sparse matrix (any object with CSR
    ``indptr``, ``indices`` and ``shape``) or an ``(indptr, indices, n)``
    tuple whose stored columns in row i are the neighbors of sample i (an
    entry for i itself is ignored). The result is reproducible for a given
    ``seed``; it can differ from phenograph's partition.

    Parameters
    ----------
    clustering_algo : {'louvain', 'leiden'}, default 'louvain'
        Community detection on the graph: this package's :class:`Louvain`
        or :class:`Leiden`.
    k : int, default 30
        Number of nearest neighbors of each sample (the sample itself not
        counted), at least 1 and fewer than the number of samples. Not read
        for a precomputed kNN graph.
    directed : bool, default False
        Only False: the graph is made symmetric before clustering. True
        raises ``ValueError``.
    prune : bool, default False
        False keeps every edge of either direction, at the mean of its two
        weights (a one-sided edge at half its weight); True keeps only the
        edges whose two samples list each other, at the product of the two
        weights.
    min_cluster_size : int, default 10
        Samples in a community of this many samples or fewer are labelled -1
        (phenograph keeps a community of more than ``min_cluster_size``).
    jaccard : bool, default True
        Only True: the edge weights are Jaccard indices. False (phenograph's
        Gaussian kernel weights) raises ``ValueError``.
    primary_metric : str, default 'euclidean'
        Distance of the nearest-neighbor search: 'euclidean'. For another
        distance, compute the kNN graph with :class:`NearestNeighbors` and
        pass it to ``fit``; 'manhattan', 'cosine', 'correlation' and other
        names raise ``ValueError`` for a data matrix.
    n_jobs : int, default -1
        Accepted for compatibility; the computation always uses the whole
        device (or every core of the CPU).
    q_tol : float, default 1e-3
        Louvain: the minimum modularity gain for another level.
    louvain_time_limit : int, default 2000
        Accepted for compatibility; Louvain runs until it converges.
    nn_method : {'kdtree', 'brute'}, default 'kdtree'
        Accepted for compatibility: both name the one exact search.
    partition_type : str, type or None, default None
        Leiden: the leidenalg partition type, by name or class:
        'RBConfigurationVertexPartition' (the default for None) and
        'ModularityVertexPartition' optimize modularity,
        'CPMVertexPartition' the Constant Potts Model,
        'RBERVertexPartition', 'SignificanceVertexPartition' and
        'SurpriseVertexPartition' leidenalg's RBER, Significance and Surprise,
        as :class:`Leiden`'s ``objective_function`` names them
        (Significance needs ``use_weights=False``).
    resolution_parameter : float or None, default 1
        Leiden: the resolution of the quality function; None is 1.
        Significance and Surprise take None or 1.
    n_iterations : int, default -1
        Leiden: iterations of the whole algorithm; a negative value runs
        until the quality stops improving. 0 raises ``ValueError``.
    use_weights : bool, default True
        Leiden: cluster the weighted graph; False gives every edge weight 1.
        Louvain always uses the weights, as phenograph's does.
    seed : int or None, default None
        Leiden: seed of the node coloring that fixes the order of the moves
        (None is 0).
    numeric_mode : {'identical', 'fast'} or None, default None
        Numeric mode for this estimator. None uses the process default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device.

    Attributes
    ----------
    labels_ : Array of shape (n_samples,), int32
        Community of each sample, numbered by size; -1 for a sample of a
        community of ``min_cluster_size`` samples or fewer.
    n_communities_ : int
        Number of communities kept (labelled 0 and up).
    Q_ : float
        Modularity (Louvain) or quality (Leiden) of the partition before
        the cut, computed in float32.
    n_iterations_ : int
        Louvain levels or Leiden iterations run.
    graph_ : CSR graph of shape (n_samples, n_samples)
        The symmetric weighted graph that was clustered, as a record with
        the CSR arrays ``indptr`` and ``indices`` (int32) and ``data``
        (float32), ``shape`` and ``format == "csr"``, columns sorted within
        each row (phenograph returns its lower triangle).

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> X = np.vstack([rng.normal(c, 0.5, size=(200, 5)) for c in (0, 4, 8)]).astype(np.float32)
    >>> labels = mojolearn.PhenoGraph(k=15).fit_predict(X)
    """
    _mojolearn_native_public = True
    _mojolearn_device = True

    def __init__(self, clustering_algo="louvain", k=30, directed=False, prune=False, min_cluster_size=10,
                 jaccard=True, primary_metric="euclidean", n_jobs=-1, q_tol=1e-3, louvain_time_limit=2000,
                 nn_method="kdtree", partition_type=None, resolution_parameter=1, n_iterations=-1,
                 use_weights=True, seed=None, *, numeric_mode=None, device=None):
        self.clustering_algo = clustering_algo
        self.k = k
        self.directed = directed
        self.prune = prune
        self.min_cluster_size = min_cluster_size
        self.jaccard = jaccard
        self.primary_metric = primary_metric
        self.n_jobs = n_jobs
        self.q_tol = q_tol
        self.louvain_time_limit = louvain_time_limit
        self.nn_method = nn_method
        self.partition_type = partition_type
        self.resolution_parameter = resolution_parameter
        self.n_iterations = n_iterations
        self.use_weights = use_weights
        self.seed = seed
        self.numeric_mode = numeric_mode
        self.device = device

    def fit(self, X, y=None):
        """Cluster the samples.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features), sparse matrix, or tuple
            The data, or a precomputed kNN graph (a sparse matrix or an
            ``(indptr, indices, n)`` tuple whose row i lists the neighbors
            of sample i).
        y : None
            Ignored.

        Returns
        -------
        self : PhenoGraph
            The fitted estimator.

        Raises
        ------
        ValueError
            If a parameter is outside the values above, X contains NaN or
            infinity, a neighbor index is outside [0, n) or listed twice in
            one row, or no two neighbor lists overlap.
        """
        return _NATIVE(self, _OP.family_xn_graph_phenograph_fit, (None, X), _NATIVE_CONTEXT)

    def fit_predict(self, X, y=None):
        """Cluster the samples and return ``labels_``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features), sparse matrix, or tuple
            The data, or a precomputed kNN graph.
        y : None
            Ignored.

        Returns
        -------
        labels : Array of shape (n_samples,), int32
            Community of each sample (-1: a community of
            ``min_cluster_size`` samples or fewer).
        """
        return _NATIVE(self, _OP.family_xn_graph_phenograph_fit_predict, (None, X), _NATIVE_CONTEXT)


# glue: once at import. The neighbors door holds this class's public name;
# imported first, this module imports it, and it imports every neighbors
# algorithm module (this one included).
from . import _expansion_neighbors  # noqa: E402,F401
