# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""connected_components (x_neighbors through the family owner).

Its public name is held by `_expansion_neighbors.py`, which imports this
module; `_neighbors_common.py` holds the family owner.
"""
# glue: once at import: the function keeps `mojolearn._expansion_neighbors` as
# its module (`_neighbors_common`).
globals()["__name__"] = __package__ + "._expansion_neighbors"
from ._neighbors_common import _NATIVE, _NATIVE_CONTEXT, _OP

# ====================================================================== connected components
# The labels come from the min-label product iteration (DBSCAN's
# weak_cc; cuGraph weakly_connected_components_impl.cuh), integers only.
def connected_components(A, directed=True, connection="weak", return_labels=True, numeric_mode=None, *,
                         device=None):
    """Connected components of a graph.

    Follows ``scipy.sparse.csgraph.connected_components``. An edge is any
    nonzero entry of the adjacency matrix. Weak connectivity ignores edge
    direction. Components are numbered in order of their lowest node, so
    component 0 holds node 0, as scipy numbers them.

    Parameters
    ----------
    A : array-like of shape (n, n), scipy.sparse matrix, or tuple
        Adjacency matrix: a dense square array, a scipy.sparse matrix (any
        format), or an ``(indptr, indices, n)`` CSR tuple.
    directed : bool, default True
        Whether the graph is directed.
    connection : {'weak', 'strong'}, default 'weak'
        Connectivity type. ``'strong'`` on a directed graph raises
        ``NotImplementedError``; on an undirected graph it equals
        ``'weak'``. Other values raise ``ValueError``.
    return_labels : bool, default True
        Also return the component label of each node.
    numeric_mode : {'identical', 'fast'} or None, default None
        Numeric mode for the call. None uses the
        process default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device,
        'cpu' runs on the CPU and 'gpu' requires a GPU installation. Other
        values raise ValueError.

    Returns
    -------
    n_components : int
        Number of connected components.
    labels : Array of shape (n,), int32
        Component of each node; returned only when ``return_labels`` is True.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> A = (np.random.default_rng(0).random((500, 500)) < 0.002).astype(np.float32)
    >>> n_components, labels = mojolearn.connected_components(A, directed=False)
    """
    return _NATIVE(None, _OP.family_xn_graph_connected_components,
                   (numeric_mode, A, directed, connection, return_labels, device), _NATIVE_CONTEXT)


# glue: once at import. The neighbors door holds this function's public name;
# imported first, this module imports it, and it imports every neighbors
# algorithm module (this one included).
import importlib as _importlib  # noqa: E402
_importlib.import_module(__package__ + "._expansion_neighbors")


