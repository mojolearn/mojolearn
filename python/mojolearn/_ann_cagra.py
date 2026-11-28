# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""CagraIndex (bindings/neighbors_ann_native_door.mojo).

Its public name is held by `_expansion_ann.py`, which imports this module and
registers its save schema; `_ann_common.py` holds the bases and the owners.
"""
# glue: once at import: the class keeps `mojolearn._expansion_ann` as its
# module (`_ann_common`).
globals()["__name__"] = __package__ + "._expansion_ann"
from ._mode import NumericModeMixin
from ._ann_common import _FAMILY, _FAMILY_CONTEXT, _AnnResident, _AnnSaved, _ann_int, _native_ann_method

# IDENTICAL by construction (x_ann/cagra_core.mojo). random_state r >= 0
# picks start node t as splitmix64 of (r + 1, t) mod n (cg_seed_node).
class CagraIndex(_AnnResident, _AnnSaved, NumericModeMixin):
    """Graph-based approximate nearest-neighbor index (CAGRA).

    Follows cuVS's ``cagra``. `fit` builds an exact k-nearest-neighbor graph
    of degree `intermediate_graph_degree`, prunes it to `graph_degree` with
    cuVS's rank-based detour pruning, and adds reverse edges. `search` walks
    the graph greedily from a set of start nodes, keeping the best
    `itopk_size` candidates, and returns squared Euclidean distances. Ties are
    broken by row id and the start nodes are the same for every query, so
    results are reproducible. The index keeps a copy of the dataset, as
    cuVS's does. On a GPU the fitted index stays on the device between
    searches; each search uploads only its queries.

    Parameters
    ----------
    graph_degree : int, default 32
        Out-degree of the final graph. Capped at `intermediate_graph_degree`.
    intermediate_graph_degree : int, default 64
        Degree of the k-NN graph built before pruning. Capped at
        ``n_samples - 1``.
    n_neighbors : int, default 8
        Number of neighbors `search` returns per query.
    itopk_size : int, default 64
        Number of candidates kept during the search. Larger values give
        better recall and slower searches.
    search_width : int, default 1
        Number of candidates whose neighbors are expanded per iteration.
    max_iterations : int, default 0
        Search iterations; 0 means `itopk_size`. The search runs at least
        ``2 * itopk_size + ceil(log(n_samples) / log(graph_degree / 2))``
        iterations, so the walk can converge.
    n_seeds : int, default 0
        Number of start nodes; 0 means cuVS's default,
        ``itopk_size + search_width * graph_degree``. The search uses at
        least ``262144 // n_features`` start nodes, so graphs that split into
        separate components are still reached; the count is capped at the
        number of rows.
    random_state : int or None, default None
        Seed for the start nodes, in the role of cuVS's ``rand_xor_mask``.
        None takes evenly spaced nodes; a non-negative int takes seeded
        pseudo-random nodes. Either way every query uses the same start nodes.
    numeric_mode : str or None, default None
        Numeric mode for this estimator; None uses the package default set
        with `mojolearn.set_numeric_mode`.

    Attributes
    ----------
    dataset_ : ndarray of shape (n_samples, n_features), float32
        The indexed rows.
    graph_ : ndarray of shape (n_samples, ``graph_degree_``), int32
        Neighbor ids of each row in the search graph.
    ``graph_degree_`` : int
        The graph degree used, after capping.
    n_features_in_ : int
        Number of features seen during `fit`.
    n_rows_ : int
        Number of indexed rows.

    Raises
    ------
    TypeError
        If an integer parameter is not an int.
    ValueError
        If `random_state` is negative.

    See Also
    --------
    IVFIndex, IVFPQIndex : Inverted-list indexes.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> X = np.random.default_rng(0).random((1000, 8), dtype=np.float32)
    >>> index = mojolearn.CagraIndex(n_neighbors=5).fit(X)
    >>> distances, indices = index.search(X[:10])
    >>> indices.shape
    (10, 5)
    """

    _BINDING = "_mojolearn_x_ann"
    _SAVE_FORMAT = "mojolearn-cagra-2"
    _SAVE_PARAMS = ("graph_degree", "intermediate_graph_degree", "n_neighbors", "itopk_size", "search_width",
                    "max_iterations", "n_seeds", "random_state")
    _SAVE_FITTED = ("n_features_in_", "n_rows_", "graph_degree_")
    _SAVE_ARRAYS = (("dataset_", "<f4"), ("graph_", "<i4"))

    #: This class takes `device=`: its doors take every compiled module from the
    #: estimator's device route, and the check builds its other side as the same
    #: estimator on the other device, in this process (`_check_both.on_device`).
    _mojolearn_device = True

    def __init__(self, graph_degree=32, intermediate_graph_degree=64, n_neighbors=8, itopk_size=64,
                 search_width=1, max_iterations=0, n_seeds=0, random_state=None, *, device=None):
        self.graph_degree = graph_degree
        self.intermediate_graph_degree = intermediate_graph_degree
        self.n_neighbors = n_neighbors
        self.itopk_size = itopk_size
        self.search_width = search_width
        self.max_iterations = max_iterations
        self.n_seeds = n_seeds
        self.random_state = random_state
        self.device = device

    _KIND = 3

    def _p(self, name):
        return _ann_int("CagraIndex", name, getattr(self, name))

    def _rs(self):
        """The kernels' seed word: 0 for None, r + 1 for random_state r
        (reduced into the int31 range the kernel argument holds)."""
        r = self.random_state
        if r is None:
            return 0
        r = _ann_int("CagraIndex", "random_state", r)
        if r < 0:
            raise ValueError("mojolearn CagraIndex: random_state must be None or >= 0")
        return r % 2147483646 + 1

    @_native_ann_method
    def fit(self, X, y=None):
        """Build the search graph from `X`.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Rows to index, converted to float32. The index keeps them.
        y : None
            Ignored.

        Returns
        -------
        self : CagraIndex
            The fitted index.
        """
        return _FAMILY(self, "family_xn_ann_cagra_fit", (None, X, y), _FAMILY_CONTEXT)

    @_native_ann_method
    def search(self, queries, filter=None):
        """Find the approximate nearest indexed rows of each query.

        Parameters
        ----------
        queries : array-like of shape (n_queries, n_features)
            Query rows, converted to float32.
        filter : array-like of bool, shape (n_rows_,), optional
            One flag per indexed row; a row flagged False is never returned.
            As in cuVS's single-CTA search, the filter is applied after the
            graph walk, over the `itopk_size` candidates: removed rows still
            guide the walk, and the answer is the first `n_neighbors` kept
            candidates in (distance, id) order. Distances are the same values
            the unfiltered search computes.

        Returns
        -------
        distances : ndarray of shape (n_queries, n_neighbors), float32
            Squared Euclidean distances, ascending.
        indices : ndarray of shape (n_queries, n_neighbors), int32
            Row ids of the neighbors. With a filter, a query with fewer kept
            candidates than `n_neighbors` is padded with distance ``inf`` and
            id ``-1``.

        Raises
        ------
        ValueError
            If the index is not fitted, the queries have a different number of
            features, or `filter` has the wrong shape or dtype.
        """
        return _FAMILY(self, "family_xn_ann_cagra_search", (None, queries, filter), _FAMILY_CONTEXT)


# glue: once at import. The ANN door holds this class's public name; imported
# first, this module imports it, and it imports every ANN module (this one
# included).
import importlib as _importlib  # noqa: E402
_importlib.import_module(__package__ + "._expansion_ann")

