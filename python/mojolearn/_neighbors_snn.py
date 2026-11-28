# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""shared_neighbors_graph (x_neighbors/graph_par.mojo through the family owner).

Its public name is held by `_expansion_neighbors.py`, which imports this
module; `_neighbors_common.py` holds the family owner.
"""
# glue: once at import: the function keeps `mojolearn._expansion_neighbors` as
# its module (`_neighbors_common`).
globals()["__name__"] = __package__ + "._expansion_neighbors"
from ._neighbors_common import _NATIVE, _NATIVE_CONTEXT, _OP

# ====================================================================== shared-nearest-neighbor graph
# Reference: Seurat `FindNeighbors` / `ComputeSNN` (src/snn.cpp): the
# neighbor sets of a kNN graph, an edge between every two nodes that share a
# neighbor weighted by the Jaccard index of their sets, weights below
# `prune.SNN` dropped. One k-way merge per row of the transposed neighbor
# lists on the device (x_neighbors/graph_par.mojo `sn_drive`); integers and
# one float32 quotient per edge, so the same bits on every device.
def shared_neighbors_graph(knn, prune_snn=1 / 15, numeric_mode=None, *, device=None):
    """Shared-nearest-neighbor graph of a k-nearest-neighbor graph.

    Follows Seurat's ``FindNeighbors``: two nodes are joined when their
    neighbor sets overlap, with the Jaccard index of the two sets
    (shared neighbors over the union) as the edge weight, and weights below
    ``prune_snn`` are dropped. Seurat counts every cell among its own
    neighbors, as ``NearestNeighbors.kneighbors`` on the training data
    does; each node is then joined to itself with weight 1. The result is
    the weighted graph :class:`Louvain` and :class:`Leiden` cluster, the
    clustering step of a Seurat workflow.

    Parameters
    ----------
    knn : array-like of shape (n, k), sparse matrix, or tuple
        The neighbors of every node: an integer array whose row i lists the
        k neighbors of node i (the indices ``kneighbors`` returns), or a
        sparse kNN graph (any object with CSR ``indptr``, ``indices`` and
        ``shape``, such as a scipy.sparse matrix, or an ``(indptr, indices,
        n)`` tuple) whose stored columns in row i are the neighbors of node
        i; rows may then have different lengths.
    prune_snn : float, default 1/15
        Smallest Jaccard index kept, between 0 and 1 (Seurat's
        ``prune.SNN``). 0 keeps every pair that shares a neighbor.
    numeric_mode : {'identical', 'fast'} or None, default None
        Numeric mode for the call. None uses the process default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device,
        'cpu' runs on the CPU and 'gpu' requires a GPU installation.

    Returns
    -------
    graph : CSR graph of shape (n, n)
        The symmetric shared-nearest-neighbor graph as a record with the
        CSR arrays ``indptr`` and ``indices`` (int32) and ``data`` (float32),
        ``shape`` and ``format == "csr"``, columns sorted within each row.
        Every graph function of this package takes it as it is.

    Raises
    ------
    ValueError
        If ``prune_snn`` is outside [0, 1], a neighbor index is outside
        [0, n), or a node is listed twice among one node's neighbors.
    TypeError
        If ``knn`` is a dense array that does not hold integers.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> X = np.random.default_rng(0).normal(size=(500, 10)).astype(np.float32)
    >>> knn = mojolearn.NearestNeighbors(n_neighbors=20).fit(X).kneighbors(X, return_distance=False)
    >>> snn = mojolearn.shared_neighbors_graph(knn)
    >>> labels = mojolearn.Louvain(resolution=0.8).fit_predict(snn)
    """
    return _NATIVE(None, _OP.family_xn_graph_snn, (numeric_mode, knn, prune_snn, device), _NATIVE_CONTEXT)


# glue: once at import. The neighbors door holds this function's public name;
# imported first, this module imports it, and it imports every neighbors
# algorithm module (this one included).
import importlib as _importlib  # noqa: E402
_importlib.import_module(__package__ + "._expansion_neighbors")


