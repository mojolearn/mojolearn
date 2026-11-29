# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Louvain and Leiden community detection (x_neighbors/graph_par.mojo through
the family owner; Leiden is Louvain's stages with a refinement step).

Their public names are held by `_expansion_neighbors.py`, which imports this
module; `_neighbors_common.py` holds the base and the family owner.
"""
from ._neighbors_common import _NATIVE, _NATIVE_CONTEXT, _OP, _XNeighbors

# ====================================================================== Louvain
# References: networkx `louvain_communities` / `louvain_partitions`
# (`_one_level`, `_gen_graph`, `modularity`) and cuGraph
# cpp/src/community/louvain_impl.cuh. Parallel local moving in a PINNED
# order (x_neighbors/graph_par.mojo, DEVIATION 5204): the nodes of one
# colour of a fixed graph colouring move together instead of networkx's
# `seed` shuffle, candidate communities in ascending id, a strictly larger
# gain to move, so ties go to the lowest community id; community totals
# and the aggregation are fixed-order folds. A scipy.sparse input is read as
# CSR with sorted indices; the device checks the column order and symmetry.
class Louvain(_XNeighbors):
    """Louvain community detection on an undirected weighted graph.

    Finds communities by greedy modularity optimization, following
    networkx's ``louvain_communities``. Local moving runs in parallel in a
    fixed order (the nodes of one color of a fixed graph coloring move
    together, ties go to the lowest community id) instead of networkx's
    random shuffle, so the result is reproducible and does not depend on
    ``seed``; it can differ from networkx's partition. The graph is a
    symmetric weighted adjacency matrix given as a dense square array, a
    scipy.sparse matrix (any format; indices sorted within each row), or an
    ``(indptr, indices, n)`` CSR tuple in which every edge weighs 1. A
    non-symmetric matrix or a graph without edges raises ``ValueError``.

    Parameters
    ----------
    resolution : float, default 1.0
        Resolution of the modularity; larger values favor smaller
        communities.
    threshold : float, default 1e-7
        Minimum modularity gain for another level.
    max_level : int or None, default None
        Maximum number of levels (a positive integer); None means no limit.
    seed : int or None, default None
        Accepted for networkx compatibility; unused.
    label_order : {'first', 'size'}, default 'first'
        How communities are numbered: ``'first'`` in order of each
        community's lowest node, ``'size'`` from the largest community
        (label 0) down, ties to the community whose lowest node comes first,
        as Scanpy numbers its clusters.
    numeric_mode : {'identical', 'fast'} or None, default None
        Numeric mode for this estimator. None uses
        the process default.

    Attributes
    ----------
    labels_ : Array of shape (n,), int32
        Community of each node, numbered as ``label_order`` says.
    n_communities_ : int
        Number of communities.
    modularity_ : float
        Modularity of the partition (computed in float32).
    n_levels_ : int
        Number of levels run.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> M = np.random.default_rng(0).random((500, 500)) < 0.02
    >>> A = (M | M.T).astype(np.float32)
    >>> labels = mojolearn.Louvain().fit_predict(A)
    """
    # One-call native public methods: the family owner runs the whole lifecycle
    # (providers/python/family_public_lifecycle_pyapi_door.mojo); no _mode wrappers.
    _mojolearn_native_public = True

    #: This class takes `device=`: its doors take every compiled module from the
    #: estimator's device route, and the check builds its other side as the same
    #: estimator on the other device, in this process (`_check_both.on_device`).
    _mojolearn_device = True

    def __init__(self, resolution=1.0, *, threshold=1e-7, max_level=None, seed=None, label_order="first",
                 numeric_mode=None, device=None):
        self.resolution = resolution
        self.threshold = threshold
        self.max_level = max_level
        self.seed = seed
        self.label_order = label_order
        self.numeric_mode = numeric_mode
        self.device = device

    def fit(self, A, y=None):
        """Detect communities in the graph.

        Parameters
        ----------
        A : array-like of shape (n, n), scipy.sparse matrix, or tuple
            Symmetric weighted adjacency matrix: a dense square array, a
            scipy.sparse matrix, or an ``(indptr, indices, n)`` CSR tuple.
        y : None
            Ignored.

        Returns
        -------
        self : Louvain
            The fitted estimator.

        Raises
        ------
        ValueError
            If ``max_level`` is not a positive integer or None, the matrix is not
            symmetric, or the graph has no edges.
        """
        return _NATIVE(self, _OP.family_xn_graph_louvain_fit, (None, A), _NATIVE_CONTEXT)

    def fit_predict(self, A, y=None):
        """Detect communities and return ``labels_``.

        Parameters
        ----------
        A : array-like of shape (n, n), scipy.sparse matrix, or tuple
            Symmetric weighted adjacency matrix.
        y : None
            Ignored.

        Returns
        -------
        labels : Array of shape (n,), int32
            Community of each node.
        """
        return _NATIVE(self, _OP.family_xn_graph_louvain_fit_predict, (None, A), _NATIVE_CONTEXT)


# ====================================================================== Leiden
# Reference: Traag, Waltman & van Eck 2019 ("From Louvain to Leiden"),
# leidenalg `Optimiser.optimise_partition` and igraph `community_leiden` (the
# CPM quality), as Scanpy `tl.leiden` calls them. Louvain's graph stages with
# the refinement step between local moving and aggregation
# (x_neighbors/graph_par.mojo `ld_drive`). Parallel and fixed-order: the
# colour classes of a seeded graph colouring move together, the refinement
# merges greedily (leidenalg's randomness theta -> 0) in one pass over the
# colours, ties to the smallest community id; random_state seeds the
# colouring, not a random stream. The same bits on every device in
# `identical`; the partition can differ from leidenalg's.
class Leiden(_XNeighbors):
    """Leiden community detection on an undirected weighted graph.

    Finds communities with the Leiden algorithm (Traag, Waltman and van Eck,
    2019), the method behind Scanpy's ``tl.leiden``: local moving of nodes,
    then a refinement that splits every community into well-connected
    parts, then aggregation of the graph on the refined partition. Unlike
    Louvain, every community it returns is connected. Local moving and
    refinement run in parallel in a fixed order (the nodes of one color of
    a graph coloring move together, ties go to the lowest community id),
    so the result is reproducible for a given ``random_state``; it can
    differ from leidenalg's partition. The graph is a symmetric weighted
    adjacency matrix given as a dense square array, a scipy.sparse matrix
    (any format; indices sorted within each row), or an
    ``(indptr, indices, n)`` CSR tuple in which every edge weighs 1. A
    non-symmetric matrix or a graph without edges raises ``ValueError``.

    Parameters
    ----------
    resolution : float or None, default 1.0
        Resolution of the quality function; larger values favor smaller
        communities. None is 1.0, leidenalg's value when no resolution is
        passed. Significance and Surprise have no resolution: they take None
        or 1.0, and any other value raises ``ValueError``.
    objective_function : {'modularity', 'CPM', 'RBER', 'Significance', 'Surprise'}, default 'modularity'
        Quality to optimize: modularity with resolution, the Constant
        Potts Model, in which ``resolution`` is the edge density a community
        must exceed, or leidenalg's RBER (the Erdos-Renyi null model), in
        which a community must exceed ``resolution`` times the density of
        the whole graph (the total edge weight over ``n (n - 1) / 2``); RBER
        is CPM at that scaled resolution and ``quality_`` is that CPM
        quality. The leidenalg partition-type names Scanpy's
        ``partition_type`` takes are accepted too, in any case:
        ``'RBConfigurationVertexPartition'`` (Scanpy's default) and
        ``'ModularityVertexPartition'`` are ``'modularity'`` (the latter is
        leidenalg's with ``resolution=1``), ``'CPMVertexPartition'`` is
        ``'CPM'``, ``'RBERVertexPartition'`` is ``'RBER'``. ``'Significance'``
        (``'SignificanceVertexPartition'``) is leidenalg's Significance,
        ``sum_c C(n_c, 2) D(p_c || p)`` with ``p_c`` the edge density of
        community ``c``, ``p`` the density of the graph and ``D`` the binary
        Kullback-Leibler divergence, taken negative when its first argument is
        the smaller (as leidenalg computes it); it is defined for unweighted graphs, so
        it needs ``use_weights=False`` (or an ``(indptr, indices, n)`` tuple)
        and raises ``ValueError`` on a weighted graph. ``'Surprise'``
        (``'SurpriseVertexPartition'``) is leidenalg's asymptotic Surprise,
        ``m D(q || <q>)`` with ``q`` the fraction of the edge weight inside
        communities and ``<q>`` the fraction of node pairs inside them.
        Their refinement merges a node into the part of its community that
        raises the quality most, without the resolution-based
        well-connectedness test.
    n_iterations : int, default -1
        Number of iterations of the whole algorithm, each starting from the
        previous partition; a negative value runs until the quality stops
        improving.
    random_state : int or None, default 0
        Seed of the node coloring that fixes the order of the moves.
    label_order : {'first', 'size'}, default 'first'
        How communities are numbered: ``'first'`` in order of each
        community's lowest node, ``'size'`` from the largest community
        (label 0) down, ties to the community whose lowest node comes first,
        as Scanpy's ``tl.leiden`` numbers its clusters.
    directed : bool or None, default None
        Scanpy's ``directed``: whether the graph is read as directed. The
        graph must be symmetric, and on a symmetric graph the directed and
        undirected qualities are the same function, so every value gives
        the same partition; a value other than None, True or False raises
        ``ValueError``.
    use_weights : bool, default True
        Cluster the weighted graph; False gives every stored edge weight 1
        (Scanpy's ``use_weights``).
    numeric_mode : {'identical', 'fast'} or None, default None
        Numeric mode for this estimator. None uses the process default.

    Attributes
    ----------
    labels_ : Array of shape (n,), int32
        Community of each node, numbered as ``label_order`` says.
    n_communities_ : int
        Number of communities.
    quality_ : float
        Value of the objective function for the partition (computed in
        float32): the modularity, the CPM quality, the Significance or the
        Surprise.
    n_iterations_ : int
        Number of iterations run.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> M = np.random.default_rng(0).random((500, 500)) < 0.02
    >>> A = (M | M.T).astype(np.float32)
    >>> labels = mojolearn.Leiden(resolution=1.0).fit_predict(A)
    """
    _mojolearn_native_public = True
    _mojolearn_device = True

    def __init__(self, resolution=1.0, *, objective_function="modularity", n_iterations=-1, random_state=0,
                 label_order="first", directed=None, use_weights=True, numeric_mode=None, device=None):
        self.resolution = resolution
        self.objective_function = objective_function
        self.n_iterations = n_iterations
        self.random_state = random_state
        self.label_order = label_order
        self.directed = directed
        self.use_weights = use_weights
        self.numeric_mode = numeric_mode
        self.device = device

    def fit(self, A, y=None):
        """Detect communities in the graph.

        Parameters
        ----------
        A : array-like of shape (n, n), scipy.sparse matrix, or tuple
            Symmetric weighted adjacency matrix: a dense square array, a
            scipy.sparse matrix, or an ``(indptr, indices, n)`` CSR tuple.
        y : None
            Ignored.

        Returns
        -------
        self : Leiden
            The fitted estimator.

        Raises
        ------
        ValueError
            If ``objective_function`` is not one of the qualities above,
            ``n_iterations`` is 0, the matrix is not symmetric, the graph
            has no edges, Significance or Surprise gets a resolution other
            than None or 1.0, or Significance gets a weighted graph.
        """
        return _NATIVE(self, _OP.family_xn_graph_leiden_fit, (None, A), _NATIVE_CONTEXT)

    def fit_predict(self, A, y=None):
        """Detect communities and return ``labels_``.

        Parameters
        ----------
        A : array-like of shape (n, n), scipy.sparse matrix, or tuple
            Symmetric weighted adjacency matrix.
        y : None
            Ignored.

        Returns
        -------
        labels : Array of shape (n,), int32
            Community of each node.
        """
        return _NATIVE(self, _OP.family_xn_graph_leiden_fit_predict, (None, A), _NATIVE_CONTEXT)


# glue: once at import. The neighbors door holds these classes' public names;
# imported first, this module imports it, and it imports every neighbors
# algorithm module (this one included).
from . import _expansion_neighbors  # noqa: E402,F401

