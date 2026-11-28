# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""PageRank (x_neighbors/graph_par.mojo through the family owner).

Its public name is held by `_expansion_neighbors.py`, which imports this
module; `_neighbors_common.py` holds the base and the family owner.
"""
# glue: once at import: the class keeps `mojolearn._expansion_neighbors` as its
# module (`_neighbors_common`).
globals()["__name__"] = __package__ + "._expansion_neighbors"
from ._neighbors_common import _NATIVE, _NATIVE_CONTEXT, _OP, _XNeighbors

# ====================================================================== PageRank
# References: networkx `pagerank` (`_pagerank_scipy`: row-stochastic
# transition matrix, dangling nodes redistributed by the personalization,
# stop when sum |x - x_last| < n * tol) and cuGraph
# cpp/src/link_analysis/pagerank_impl.cuh. Each step is the pinned-fold
# GEMV of x_neighbors/graph_par.mojo `pr_step_csr`. A scipy.sparse input
# is read as CSR with sorted indices; the device checks the column order.
class PageRank(_XNeighbors):
    """PageRank scores of a directed graph by power iteration.

    Follows networkx's ``pagerank``: a row-stochastic transition matrix,
    dangling nodes' mass redistributed by ``dangling`` (or the
    personalization), and iteration until the summed absolute change is
    below ``n * tol``. The graph is a weighted adjacency matrix with
    ``A[i, j]`` the weight of the edge i -> j, given as a dense square
    array, a scipy.sparse matrix (any format; its indices must be sorted
    within each row), or an ``(indptr, indices, n)`` CSR tuple in which every
    edge weighs 1. Vectors over nodes are length-n arrays (networkx uses
    dicts over nodes 0..n-1). Computation is float32.

    Parameters
    ----------
    alpha : float, default 0.85
        Damping factor.
    personalization : array-like of shape (n,) or None, default None
        Teleport distribution, normalized to sum to one; None is uniform.
    max_iter : int, default 100
        Maximum number of iterations. Not converging raises ``RuntimeError``.
    tol : float, default 1e-6
        Per-node convergence tolerance.
    nstart : array-like of shape (n,) or None, default None
        Starting vector, normalized to sum to one; None is uniform.
    weight : bool or None, default True
        Use the edge weights. False or None treats every edge as weight 1.
    dangling : array-like of shape (n,) or None, default None
        Where the mass of nodes without out-edges goes, normalized to sum to
        one; None uses the personalization.
    numeric_mode : {'identical', 'fast'} or None, default None
        Numeric mode for this estimator. None uses
        the process default.

    The ``personalization``, ``nstart`` and ``dangling`` vectors must have
    length n, be non-negative and not all zero (``ValueError`` otherwise).

    Attributes
    ----------
    pagerank_ : Array of shape (n,), float32
        PageRank score of each node.
    n_iter_ : int
        Number of iterations run.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> A = (np.random.default_rng(0).random((500, 500)) < 0.01).astype(np.float32)
    >>> scores = mojolearn.PageRank(alpha=0.85).fit(A).pagerank_
    """
    # One-call native public methods: the family owner runs the whole lifecycle
    # (providers/python/family_public_lifecycle_pyapi_door.mojo); no _mode wrappers.
    _mojolearn_native_public = True

    #: This class takes `device=`: its doors take every compiled module from the
    #: estimator's device route, and the check builds its other side as the same
    #: estimator on the other device, in this process (`_check_both.on_device`).
    _mojolearn_device = True

    def __init__(self, alpha=0.85, *, personalization=None, max_iter=100, tol=1e-6, nstart=None, weight=True,
                 dangling=None, numeric_mode=None, device=None):
        self.alpha = alpha
        self.personalization = personalization
        self.max_iter = max_iter
        self.tol = tol
        self.nstart = nstart
        self.weight = weight
        self.dangling = dangling
        self.numeric_mode = numeric_mode
        self.device = device

    def fit(self, A, y=None):
        """Compute the PageRank scores of the graph.

        Parameters
        ----------
        A : array-like of shape (n, n), scipy.sparse matrix, or tuple
            Weighted adjacency matrix (``A[i, j]`` is the weight of i -> j): a
            dense square array, a scipy.sparse matrix, or an
            ``(indptr, indices, n)`` CSR tuple.
        y : None
            Ignored.

        Returns
        -------
        self : PageRank
            The fitted estimator, with ``pagerank_`` and ``n_iter_``.

        Raises
        ------
        RuntimeError
            If the iteration does not converge within ``max_iter`` steps.
        """
        return _NATIVE(self, _OP.family_xn_graph_pagerank_fit, (None, A), _NATIVE_CONTEXT)


# glue: once at import. The neighbors door holds this class's public name;
# imported first, this module imports it, and it imports every neighbors
# algorithm module (this one included).
import importlib as _importlib  # noqa: E402
_importlib.import_module(__package__ + "._expansion_neighbors")


