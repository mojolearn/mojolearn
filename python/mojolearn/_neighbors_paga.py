# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""PAGA (x_neighbors/graph_par.mojo through the family owner).

Its public name is held by `_expansion_neighbors.py`, which imports this
module; `_neighbors_common.py` holds the base and the family owner.
"""
# glue: once at import: the class keeps `mojolearn._expansion_neighbors` as its
# module (`_neighbors_common`).
globals()["__name__"] = __package__ + "._expansion_neighbors"
from ._neighbors_common import _NATIVE, _NATIVE_CONTEXT, _OP, _XNeighbors

# ====================================================================== PAGA
# Reference: Scanpy `tl.paga` (Wolf et al. 2019), `PAGA._compute_connectivities_v1_2`
# and `_get_connectivities_tree_v1_2`: the observed inter-group edge count
# against the count expected when edges connect at random, and the maximum
# spanning tree of the edge counts. Integer counts by atomics and a
# widest-path closure for the tree (x_neighbors/graph_par.mojo `pg_drive`).
class PAGA(_XNeighbors):
    """Partition-based graph abstraction of a neighbor graph and its groups.

    Follows Scanpy's ``tl.paga`` (model ``'v1.2'``): for every two groups
    of nodes, the number of graph edges between them is compared with the
    number expected if every node's edges went to random nodes, giving a
    connectivity between 0 and 1; the spanning tree that keeps the most
    edges summarizes the groups' layout. Every stored edge of the graph
    counts once (Scanpy passes the kNN distances graph). Ties between equal
    edge counts in the tree go to the pair of lower group indices.

    Parameters
    ----------
    model : {'v1.2'}, default 'v1.2'
        The PAGA connectivity model.
    numeric_mode : {'identical', 'fast'} or None, default None
        Numeric mode for this estimator. None uses the process default.

    Attributes
    ----------
    connectivities_ : CSR graph of shape (n_groups, n_groups), float32
        Symmetric connectivity of every two groups joined by an edge
        (Scanpy's ``uns['paga']['connectivities']``), as a record with the
        CSR arrays ``indptr``, ``indices`` and ``data`` and ``shape``; the
        diagonal is empty.
    connectivities_tree_ : CSR graph of shape (n_groups, n_groups), float32
        The connectivities on the edges of the spanning tree, stored in
        both directions (Scanpy's ``connectivities_tree`` stores one).
    group_sizes_ : Array of shape (n_groups,), int32
        Number of nodes in each group.
    n_groups_ : int
        Number of groups: the largest label plus one.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> X = np.random.default_rng(0).normal(size=(500, 10)).astype(np.float32)
    >>> knn = mojolearn.NearestNeighbors(n_neighbors=15).fit(X).kneighbors(X, return_distance=False)
    >>> graph = mojolearn.shared_neighbors_graph(knn)
    >>> labels = mojolearn.Leiden().fit_predict(graph)
    >>> paga = mojolearn.PAGA().fit(graph, labels)
    >>> paga.connectivities_.shape == (paga.n_groups_, paga.n_groups_)
    True
    """
    _mojolearn_native_public = True
    _mojolearn_device = True

    def __init__(self, model="v1.2", *, numeric_mode=None, device=None):
        self.model = model
        self.numeric_mode = numeric_mode
        self.device = device

    def fit(self, A, y):
        """Compute the group connectivities.

        Parameters
        ----------
        A : array-like of shape (n, n), sparse matrix, or tuple
            The neighbor graph: a dense square array (a nonzero cell is an
            edge), a sparse matrix (any object with CSR ``indptr``,
            ``indices`` and ``shape``) or an ``(indptr, indices, n)`` CSR
            tuple (every stored entry is an edge).
        y : array-like of shape (n,)
            Group of every node, integers numbered from 0.

        Returns
        -------
        self : PAGA
            The fitted estimator.

        Raises
        ------
        ValueError
            If ``model`` is not 'v1.2', the graph has fewer than 2 nodes,
            ``y`` does not have one label per node, or a label is negative
            or larger than n - 1.
        """
        return _NATIVE(self, _OP.family_xn_graph_paga_fit, (None, A, y), _NATIVE_CONTEXT)


# glue: once at import. The neighbors door holds this class's public name;
# imported first, this module imports it, and it imports every neighbors
# algorithm module (this one included).
import importlib as _importlib  # noqa: E402
_importlib.import_module(__package__ + "._expansion_neighbors")


