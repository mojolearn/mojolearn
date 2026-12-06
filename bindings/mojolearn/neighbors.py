# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# References: `NearestNeighbors` follows cuVS's brute force;
# `KNeighborsClassifier` and `KNeighborsRegressor` follow cuML's
# `kneighbors_classifier.pyx` / `kneighbors_regressor.pyx` over
# `ML::knn_classify` / `ML::knn_regress` (`neighbors/impl/knn/knn.mojo`,
# `neighbors/impl/selection/knn.mojo`).
"""Exact nearest-neighbor search on the GPU, and the k-NN classifier,
k-NN regressor and radius search built on it.

`NearestNeighbors` follows cuVS's brute force; `KNeighborsClassifier` and
`KNeighborsRegressor` follow cuML's estimators of the same names;
`RadiusNeighbors` returns every neighbor within a radius over a random ball
cover. Every search is exact, never approximate.
"""

from . import _mojolearn, _native_archive_bridge, _native_family_bridge
from ._mode import NumericModeMixin as _NumericModeMixin
from ._native_neighbor_queries import native_method as _native_query_method
from . import _digest_rows_neighbors  # noqa: F401 - the neighbors family's digest and validation rows, before any class

#: the x_neighbors binding, which holds the p2m_* ops the data loops below
#: run through (lane apple-fast-py2mojo-neighbors)
_XN = "_mojolearn_x_neighbors"

_DEFAULT_QUERY_TILE = 0  # Ask the compiled planner for its measured default.

#: The model file format (the knn host inference lane, 2026-09-14). `save`
#: writes exactly what `kneighbors` / `predict` read, raw bytes and exact
#: dtypes, natively (bindings/archive_schema_native_door.mojo), so equal models give
#: equal file hashes on every machine; `load` refuses a cast. The
#: index is the fitted `<f4` `(n_samples_fit_, n_features_in_)` block, the
#: classifier's labels the `<i4` `(n_outputs, n_samples_fit_)` column block
#: the binding takes (policy 6), the regressor's the same in `<f4`; `p`
#: travels as `<f8` and the three names (`metric`, `algorithm`, `weights`)
#: as text. `mojolearn.host_model(path)` predicts from the file on a CPU
#: with no GPU through `bindings/_mojolearn_core_host.mojo`.
_KNN_FORMAT = "mojolearn-knn-1"
#: RadiusNeighbors' model file (the neighbors and density inference lane,
#: 2026-09-15): the `<f4` index as fitted, `radius`, `p` as `<f8`, `metric`
#: and `algorithm` as text, `meta` `<i8` [n_features_in_, n_samples_fit_].
#: What `radius_neighbors` reads and nothing else; `mojolearn.host_model`
#: queries it on a CPU through the core host binding's
#: radius_neighbors_count and radius_neighbors_fill.
_RADIUS_FORMAT = "mojolearn-radius-1"

# The compiled saved-model owner, connected once at import: RadiusNeighbors'
# `save` and `load` are one native call each (bindings/archive_schema_native_door.mojo
# writes the schema registered below the class; host_archive_native.mojo
# builds the loaded model with `load`'s refusals). The k-NN classes are
# connected the same way: their device index is released by the native
# finalizer (`_native_archive_bridge.lifetime`), not a Python `__del__`.
_ARCHIVE, _ARCHIVE_CONTEXT = _native_archive_bridge.connect()
# The compiled family owner (bindings/neighbors_native_unpack.mojo): RadiusNeighbors
# `fit` is one native call; its refusals read the metric tables connected
# below them.
_NATIVE, _NATIVE_CONTEXT = _native_family_bridge.connect("cluster")


# The metric and weights resolution (the brute-force and ball-cover metric
# tables, `p`, the weights names and every refusal's wording) is native:
# neighbors/neighbors_knn_run.mojo `knn_metric_code`, `knn_rbc_metric_code`,
# `knn_metric_resolve`, `knn_rbc_metric_resolve`, `knn_weights_code`, read by
# bindings/neighbors_knn_native_door.mojo and bindings/host_archive_native_door.mojo.
# The shared native label, weight and score steps (bindings/classical_labels_door.mojo)
# the neighbors family's one-call methods read (encode/decode, accuracy, R^2).
from ._native_labels_bridge import label_context as _label_context  # noqa: E402
_native_family_bridge.tables(**_label_context())


# Maintainer notes (moved from the docstring):
# - Reference: cuVS's fused L2 kernel. Exact by deliberate scope: an
#   approximate index is a different algorithm with a different contract.
# - Honored/refused rows were measured row by row by `tools/e2u_matrix_fit.py`.
# - n_neighbors above n_samples_fit is refused: the reference's short-index
#   fill is not implemented (knn_brute_force.mojo). Under
#   IDENTICAL a k above 1024 selects in rounds of 1024 and
#   merges index tiles by binary search (DEVIATION 6300,
#   neighbors/checks/select_radix_identical.mojo); the answer is the same
#   ascending (distance, index) list. FAST runs k > 256 through the radix
#   select (reference: RAFT).
# - query_tile is a memory number only (`check_knn_tiled_is_query_tile_
#   invariant`). The planner: NVIDIA IDENTICAL starts at 512, other modes and
#   columns at 256.
# - metric: the rows of cuML's `_build_metric_type`
#   (nearest_neighbors.pyx:520-553) this tree computes, plus the extra
#   metrics (distance_ops.mojo::extra_metric_cell); haversine is refused by
#   name (no pinned arcsin).
# - p: refused at p <= 0, inf, NaN and subnormal (DEVIATION 552 -- 1/p and
#   the vendor flush policy). cuML passes self.p for every metric
#   (nearest_neighbors.pyx:852-854) and every non-Lp op discards it; here a
#   non-default p under another metric is refused rather than ignored.
# - algorithm 'rbc': exact k-NN over a random ball cover (DEVIATIONS 558 to
#   567). 'kd_tree' / 'ball_tree' are an engineering refusal (see the
#   message in `_check_refusals`).
# - The arm (fused vs tiled, `KNN_METHOD_AUTO`) is not a parameter by design
#   (POLICY CHOICE 4); under NUMERIC_IDENTICAL AUTO is pinned to the tiled
#   arm on every column (DEVIATION 509).
class NearestNeighbors(_NumericModeMixin):
    """Exact k-nearest-neighbor search.

    Every query is compared against every fitted point (``algorithm='brute'``,
    the default), or searched over an exact random ball cover index
    (``algorithm='rbc'``). Both return the exact neighbors; there is no
    approximate index and no recall to trade away. Input is converted to
    float32. Neighbors come back nearest first, with ties in distance broken
    by the lower index.

    Parameters
    ----------
    n_neighbors : int, default 5
        Number of neighbors returned by `kneighbors`, scikit-learn's default.
        Must be between 1 and the number of fitted samples; a larger value
        raises ``ValueError``.
    radius : float, default 1.0
        Default radius of `radius_neighbors` and `radius_neighbors_graph`,
        scikit-learn's default. Must be positive and finite when a radius
        query runs.
    query_tile : int, default 0
        Queries processed per pass. It changes memory use only, never the
        answer. ``0`` lets the library choose, within its workspace limit and
        clamped to the query count; a positive value requests a fixed
        starting size. ``used_query_tile_`` reports the size that ran.
    metric : str, default 'euclidean'
        Distance, by name. With ``algorithm='brute'`` or ``'auto'``:
        'euclidean'/'l2', 'sqeuclidean', 'manhattan'/'l1'/'cityblock'/
        'taxicab', 'chebyshev'/'linf', 'cosine', 'minkowski'/'lp',
        'canberra', 'braycurtis', 'correlation', 'jensenshannon' (needs
        ``X >= 0``) and 'inner_product' (a similarity: larger is nearer, and
        `kneighbors` returns the products themselves). For molecular
        fingerprints: 'tanimoto' (also named 'jaccard'), the Tanimoto
        distance ``1 - |a & b| / |a | b|`` on bit-packed rows (an integer
        array, for example ``numpy.packbits(bits, axis=1)``; kept as given,
        never converted to float32) or on boolean rows with one column per
        bit, and 'minmax', ``1 - sum(min(a, b)) / sum(max(a, b))`` on
        non-negative counts. Two rows with no bit set (or all-zero counts)
        are at distance 0. A model fitted on these metrics cannot be saved
        with `save`. With
        ``algorithm='rbc'``, only true metrics: 'euclidean'/'l2',
        'manhattan'/'l1'/'cityblock'/'taxicab', 'chebyshev'/'linf' and
        'minkowski'/'lp' with ``p >= 1``. 'haversine', a callable and
        unknown names raise ``ValueError``.
    algorithm : {'brute', 'auto', 'rbc'}, default 'brute'
        'brute' and 'auto' (which means 'brute') compare every pair. 'rbc'
        searches an exact random ball cover, whose pruning rests on the
        triangle inequality, so it accepts only true metrics. 'kd_tree' and
        'ball_tree' raise ``ValueError``.
    p : float, default 2
        Minkowski exponent, read only by ``metric='minkowski'`` (or 'lp').
        It must be finite and positive (and at least 1 with
        ``algorithm='rbc'``). Under any other metric, a value other than 2
        raises ``ValueError`` instead of being ignored. Unlike scikit-learn,
        ``metric='minkowski', p=2`` runs the Minkowski computation rather
        than switching to Euclidean; the two agree to a few units in the last
        place.
    leaf_size : int, default 30
        Accepted for scikit-learn compatibility; ignored. The search is exact
        brute force, so there is no tree whose leaves it would size.
    n_jobs : int or None, default None
        Accepted for scikit-learn compatibility; ignored. The work runs on the
        device, not in host worker processes.
    numeric_mode : {'identical', 'fast'}, optional
        Numeric mode for this estimator; ``None`` uses the process default
        (`mojolearn.set_numeric_mode`). 'fast' is available on Apple GPUs
        only.

    Attributes
    ----------
    n_samples_fit_ : int
        Number of fitted samples.
    n_features_in_ : int
        Number of features seen at `fit`.
    used_query_tile_ : int or None
        Query batch size the last `kneighbors` call ran with; ``None`` after
        an ``algorithm='rbc'`` search.
    n_candidate_distances_ : int
        Set by an ``algorithm='rbc'`` search: the number of distances the
        ball cover computed.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> X = np.random.default_rng(0).random((1000, 8), dtype=np.float32)
    >>> nn = mojolearn.NearestNeighbors(n_neighbors=5).fit(X)
    >>> distances, indices = nn.kneighbors(X[:10])

    Nearest molecules by Tanimoto distance on packed fingerprints:

    >>> bits = np.random.default_rng(0).random((500, 2048)) < 0.05
    >>> fps = np.packbits(bits, axis=1)
    >>> nn = mojolearn.NearestNeighbors(n_neighbors=3, metric="tanimoto").fit(fps)
    >>> distances, indices = nn.kneighbors(fps[:2])
    """

    #: This family's binding, for `NumericModeMixin._bind`.
    _BINDING = "_mojolearn"
    #: Whether `load` hands the file's `weights` to the constructor.
    _HAS_WEIGHTS = False

    #: This class takes `device=`: its doors take every compiled module from the
    #: estimator's device route, and the check builds its other side as the same
    #: estimator on the other device, in this process (`_check_both.on_device`).
    _mojolearn_device = True
    # A native member that fits and exports its points (core/neighbors_member.mojo kind 2, lane
    # mf-member8): a meta-estimator that fits it as its final estimator (RFE with no elimination round)
    # runs its fit natively. No predict, no coef_ or feature_importances_.
    _mojolearn_member = (11, 2)

    # scikit-learn's no-op keywords, at the class too: a model the archive door loads
    # (`cls.__new__`, bindings/host_archive_native_door.mojo) never ran __init__, and its
    # get_params reads these defaults (as `device` does).
    leaf_size = 30
    n_jobs = None
    radius = 1.0

    def __init__(
        self,
        n_neighbors=5,
        query_tile=_DEFAULT_QUERY_TILE,
        *,
        radius=1.0,
        metric="euclidean",
        algorithm="brute",
        p=2,
        leaf_size=30,
        n_jobs=None,
        device=None,
    ):
        self.n_neighbors = n_neighbors
        self.radius = radius
        self.query_tile = query_tile
        self.metric = metric
        self.algorithm = algorithm
        self.p = p
        self._index = None
        self.device = device
        self.leaf_size = leaf_size
        self.n_jobs = n_jobs
        # `used_query_tile_` is set by the first query, not here: a public
        # attribute ending in an underscore marks a fitted estimator.

    # The knn host inference lane, 2026-09-14: the file holds what
    # `kneighbors` reads and nothing else.
    def save(self, path):
        """Save the fitted model to an ``.npz`` file.

        The file holds the float32 index as fitted and the parameters
        (`n_neighbors`, `query_tile`, `metric`, `p`, `algorithm`, numeric
        mode). Equal models write identical files.
        `mojolearn.host_model(path)` can search the saved model on a CPU with
        no GPU (brute force, 'euclidean' and 'sqeuclidean').

        Parameters
        ----------
        path : str or path-like
            Destination file.

        Raises
        ------
        RuntimeError
            If the model is not fitted.
        """
        return _ARCHIVE(self, "archive_save", (path,), _ARCHIVE_CONTEXT)

    @classmethod
    @_native_query_method
    def load(cls, path, *, device=None):
        """Load a model written by `save`.

        Arrays are read at their saved dtypes and never cast. A file naming
        a metric or algorithm this class refuses raises ``ValueError``, as
        `fit` would.

        Parameters
        ----------
        path : str or path-like
            File written by `save`.
        device : {None, 'gpu', 'cpu'}, default None
            Where the loaded model runs, as the constructor's `device`. None
            uses this installation's device, 'cpu' runs on the CPU and 'gpu'
            requires a GPU installation. Other values raise ValueError.

        Returns
        -------
        NearestNeighbors
            A fitted model, ready for `kneighbors`.
        """
        return _ARCHIVE(cls, "host_archive_load", (path, device), _ARCHIVE_CONTEXT)

    def _dist_params(self):
        """`[metric, metric_arg, weights]`, the list
        `bindings/_mojolearn.mojo::_dist_triple` reads. ORDER MATTERS and
        is documented there."""
        # Native (bindings/neighbors_knn_native_door.mojo `_dist_params`).
        return _NATIVE(self, "family_xn_knn_dist_params", (), _NATIVE_CONTEXT)

    def _check_refusals(self):
        """Every refusal is BY NAME with the reason, raised at fit so a
        caller learns before the index is held."""
        # Native (bindings/neighbors_knn_native_door.mojo `_check_refusals`,
        # the check `fit` runs): algorithm, metric, p and, for the k-NN
        # classes, weights, in the former order and wording.
        _NATIVE(self, "family_xn_knn_refusals", (), _NATIVE_CONTEXT)

    def _release_resident_index(self):
        """Drop the device copy, if one is held. Quiet on a binding that
        cannot be reached any more (interpreter shutdown) and on a handle
        already released (a copied instance)."""
        _NATIVE(self, "family_xn_knn_release", (), _NATIVE_CONTEXT)

    # No Python `__del__`: dropping an instance releases its device index
    # through the native finalizer connected below the class
    # (`_native_archive_bridge.lifetime`, bindings/host_archive_lifetime_door.mojo).

    def __getstate__(self):
        """A pickle or a deepcopy carries no device handle: the integer is
        meaningful only in the process and registry that minted it, and an
        unpickled instance holding it could release ANOTHER model's live
        index. The copy uploads its own index at its first call."""
        return _NATIVE(self, "family_xn_knn_getstate", (), _NATIVE_CONTEXT)

    def __setstate__(self, state):
        return _NATIVE(self, "family_xn_knn_setstate", (state,), _NATIVE_CONTEXT)

    # The device-resident index handle and the per-query reports
    # (`used_query_tile_`, `n_candidate_distances_`) live in the holder dict
    # `_resident_holder` the fit creates, so a query never changes `__dict__`
    # (scikit-learn's check_dict_unchanged). The native owners write the
    # holder (bindings/neighbors_knn_native_door.mojo `_report`) and the connected
    # attribute slot reads it (bindings/neighbor_query_native_door.mojo: an
    # AttributeError before the first query that sets a report).

    def _mojolearn_after_fit(self):
        """After every fit: release the last fit's device index and give
        the instance an empty holder for the next one."""
        self._release_resident_index()
        self.__dict__["_resident_holder"] = {}

    @_native_query_method
    def fit(self, X, y=None):
        """Store the points to search.

        Parameter checks run here, so an unsupported metric, algorithm or
        `p` raises ``ValueError`` before any search.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Points to search; converted to float32 (fingerprints under
            metric='tanimoto', 'jaccard' or 'minmax' are read as `metric`
            describes).
            A float32 C-order `X` is kept by reference, not copied, as
            scikit-learn does: after changing it in place, call `fit` again.
        y : ignored
            Accepted for scikit-learn compatibility.

        Returns
        -------
        self
        """
        return _NATIVE(self, "family_xn_knn_nn_fit", (X, y), _NATIVE_CONTEXT)


    # Maintainer notes (moved from the docstring): the kernel computes squared
    # Euclidean distances and the square root is taken on the way out, over
    # n_queries * k values. The index stays on the device (DEVIATION 2921,
    # `neighbors/resident_index.mojo`): the resident search is
    # `knn_search`'s body after its upload, so the bits are `knn_search`'s.
    # The copy is keyed on the index array's address and shape, released at
    # refit and when the instance is collected. The CPU host binding has no
    # resident entry and reads the caller's memory on every call.
    @_native_query_method
    def kneighbors(self, X, n_neighbors=None, return_distance=True):
        """Find the nearest fitted points to each query, nearest first.

        Distances are the chosen metric's ('euclidean' returns true, not
        squared, distances). Ties in distance are broken by the lower index,
        matching scikit-learn's layout and ordering.

        On a GPU the fitted points are copied to the device at the first call
        after `fit` and reused by later calls. Changing the array passed to
        `fit` in place after that is not seen; call `fit` again instead (as
        with cuML, whose `fit` copies the data to the device).

        Parameters
        ----------
        X : array-like of shape (n_queries, n_features)
            Query points; converted to float32.
        n_neighbors : int, optional
            Neighbors per query; defaults to the constructor's
            `n_neighbors`. Must be between 1 and `n_samples_fit_`.
        return_distance : bool, default True
            Return the distances as well as the indices.

        Returns
        -------
        distances : Array of shape (n_queries, n_neighbors), float32
            Returned only when `return_distance` is True.
        indices : Array of shape (n_queries, n_neighbors), int64
            Row indices into the fitted data.

        Raises
        ------
        ValueError
            If the model is not fitted, `X` has the wrong number of features,
            or `n_neighbors` is out of range.
        """
        return _NATIVE_QUERY(self, "kneighbors", (X, n_neighbors, return_distance), _QUERY_CONTEXT)

    @_native_query_method
    def radius_neighbors(self, X=None, radius=None, return_distance=True, sort_results=False):
        """Find the fitted points within `radius` of each query.

        The set is exact. It is searched over a random ball cover, whose
        pruning rests on the triangle inequality, so this method takes the
        true metrics: 'euclidean'/'l2', 'manhattan'/'l1'/'cityblock'/
        'taxicab', 'chebyshev'/'linf' and 'minkowski'/'lp' with ``p >= 1``;
        a model fitted on 'tanimoto', 'jaccard' or 'minmax' is searched by
        brute force. Other metrics raise ``ValueError``. The same neighbors
        are returned whatever `algorithm` the model was built with.

        Parameters
        ----------
        X : array-like of shape (n_queries, n_features), optional
            Query points. ``None`` queries the fitted points, and each point
            is then left out of its own neighbors, as in scikit-learn.
        radius : float, optional
            Search radius; defaults to the constructor's `radius`. Must be
            positive and finite.
        return_distance : bool, default True
            Return the distances as well as the indices.
        sort_results : bool, default False
            Sort each row by increasing distance (ties by the lower index).
            Requires ``return_distance=True``.

        Returns
        -------
        neigh_dist : ndarray of shape (n_queries,) of object
            One float32 array of distances per query. Returned only when
            `return_distance` is True.
        neigh_ind : ndarray of shape (n_queries,) of object
            One int64 array of row indices into the fitted data per query.
            Without NumPy installed, both are lists of arrays.

        Examples
        --------
        >>> import numpy as np, mojolearn
        >>> X = np.random.default_rng(0).random((200, 3), dtype=np.float32)
        >>> nn = mojolearn.NearestNeighbors(radius=0.3).fit(X)
        >>> dist, ind = nn.radius_neighbors(X[:2], sort_results=True)
        """
        return _NATIVE_QUERY(self, "rn_neighbors", (X, radius, return_distance, sort_results), _QUERY_CONTEXT)

    @_native_query_method
    def radius_neighbors_graph(self, X=None, radius=None, mode="connectivity", sort_results=False):
        """The neighbors within `radius` of each query as a sparse graph.

        Row ``i`` holds the fitted points within `radius` of query ``i``
        (the same set as `radius_neighbors`; with ``X=None`` each point is
        left out of its own row).

        Parameters
        ----------
        X : array-like of shape (n_queries, n_features), optional
            Query points; ``None`` uses the fitted points.
        radius : float, optional
            Search radius; defaults to the constructor's `radius`.
        mode : {'connectivity', 'distance'}, default 'connectivity'
            'connectivity' stores 1.0 for every neighbor, 'distance' its
            distance.
        sort_results : bool, default False
            Store each row's entries by increasing distance.

        Returns
        -------
        graph : CSR graph of shape (n_queries, n_samples_fit_)
            A record with the CSR arrays ``indptr`` and ``indices`` (int32)
            and ``data`` (float32), ``shape`` and ``format == "csr"``;
            ``scipy.sparse.csr_matrix((g.data, g.indices, g.indptr),
            shape=g.shape)`` builds a SciPy matrix from it.

        Examples
        --------
        >>> import numpy as np, mojolearn
        >>> X = np.random.default_rng(0).random((200, 3), dtype=np.float32)
        >>> g = mojolearn.NearestNeighbors(radius=0.3).fit(X).radius_neighbors_graph(mode="distance")
        """
        return _NATIVE_QUERY(self, "rn_graph", (X, radius, mode, sort_results), _QUERY_CONTEXT)


# Maintainer notes (moved from the docstring):
# - Reference: cuML's `KNeighborsClassifier`; `predict` is `knn_classify`,
#   the tie rule cuML's `class_vote_kernel`
#   (`src_prims/selection/knn.cuh:74-109`), scikit-learn's `mode`. The vote
#   is a serial fold per query in neighbor order, so it is bit-identical in
#   both numeric modes by construction (`neighbors/impl/selection/knn.mojo`,
#   DEVIATION 542). Rows measured by `tools/e2u_matrix_fit.py`.
# - weights='distance' is DEVIATION 556 (scikit-learn `_base.py:108-113`).
#   The weighted arm asks the search for the rooted distance where the
#   uniform arm asks for the squared one, because a weight reads the value
#   and a vote only the order (estimator.mojo policy 8).
# - algorithm='rbc' is refused: knn_classify searches inside its own entry
#   point, so 'rbc' would be accepted and inert.
# - y: any int values, multi-output as cuML's `vector<int*> y`.
# - classes_: the pyx's `cp.unique`; `_labels.sorted_classes`, DEVIATION
#   2340 (a list rather than an ndarray). The Mojo side recomputes the set
#   with `getUniquelabels` and `predict` asserts the two agree.
class KNeighborsClassifier(NearestNeighbors):
    """Classifier that votes among the k nearest training points.

    For each query, the classes of its `n_neighbors` nearest training points
    are counted and the most frequent wins; a tie goes to the lowest class in
    sorted order, as in cuML and scikit-learn. With ``weights='distance'``
    each neighbor's vote is weighted by ``1 / distance``. Neighbor search is
    exact brute force, as in `NearestNeighbors`.

    Parameters
    ----------
    n_neighbors : int, default 5
        Number of neighbors that vote. Must be between 1 and the number of
        training samples.
    query_tile : int, default 0
        As in `NearestNeighbors`: memory use only, never the answer.
    weights : {'uniform', 'distance'} or None, default 'uniform'
        'uniform' (or ``None``) gives every neighbor one vote. 'distance'
        follows scikit-learn: weight ``1 / d``, and when a query has
        neighbors at distance exactly zero, those neighbors get weight 1 and
        the others in that row get 0. A callable raises ``ValueError``.
        'distance' with ``metric='inner_product'`` raises ``ValueError``
        (an inner product is a similarity, not a distance).
    metric : str, default 'euclidean'
        As in `NearestNeighbors` with ``algorithm='brute'``.
    algorithm : {'brute', 'auto'}, default 'brute'
        Exact brute force. 'rbc' raises ``ValueError`` here; use
        ``NearestNeighbors(algorithm='rbc').kneighbors`` and vote on the
        result instead.
    p : float, default 2
        As in `NearestNeighbors`.
    leaf_size : int, default 30
        Accepted for scikit-learn compatibility; ignored. The search is exact
        brute force, so there is no tree whose leaves it would size.
    n_jobs : int or None, default None
        Accepted for scikit-learn compatibility; ignored. The work runs on the
        device, not in host worker processes.
    numeric_mode : {'identical', 'fast'}, optional
        As in `NearestNeighbors`.

    Attributes
    ----------
    classes_ : list of int, or list of lists for a 2-D `y`
        Sorted unique labels per output, as Python ints (a list, not an
        ndarray).
    outputs_2d_ : bool
        Whether `y` had more than one output column.
    n_samples_fit_ : int
        Number of training samples.
    n_features_in_ : int
        Number of features seen at `fit`.
    used_query_tile_ : int
        Query batch size the last prediction ran with.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> X = rng.random((1000, 8), dtype=np.float32)
    >>> y = (X[:, 0] > 0.5).astype(np.int32)
    >>> clf = mojolearn.KNeighborsClassifier(n_neighbors=5).fit(X, y)
    >>> labels = clf.predict(X[:10])
    >>> proba = clf.predict_proba(X[:10])
    """

    #: scikit-learn's estimator kind: `cross_val_score` stratifies a
    #: classifier's default folds, as scikit-learn's does.
    _estimator_type = "classifier"
    # Runs as a native member of a meta-estimator: (member family, kind) of
    # core/member_families.mojo (MEMBER_FAMILY_NEIGHBORS = 11) and core/neighbors_member.mojo.
    _mojolearn_member = (11, 0)

    def __init__(
        self,
        n_neighbors=5,
        query_tile=_DEFAULT_QUERY_TILE,
        *,
        weights="uniform",
        metric="euclidean",
        algorithm="brute",
        p=2,
        leaf_size=30,
        n_jobs=None,
        device=None,
    ):
        super().__init__(
            n_neighbors, query_tile, metric=metric, algorithm=algorithm, p=p,
            leaf_size=leaf_size, n_jobs=n_jobs, device=device
        )
        self.weights = weights
        self._y_cols = None

    _HAS_WEIGHTS = True

    # File members: the index and parameters `NearestNeighbors.save` writes,
    # `weights`, the `<i4` label columns the binding takes (`_y_cols`,
    # policy 6), `classes` (`<i8`, every output's sorted classes
    # concatenated) and `class_counts` (`<i8`, one per output). The knn host
    # inference lane, 2026-09-14.
    def save(self, path):
        """Save the fitted model to an ``.npz`` file.

        The file holds the training points, labels, classes and parameters.
        `mojolearn.host_model(path)` can predict from it on a CPU with no
        GPU.

        Parameters
        ----------
        path : str or path-like
            Destination file.

        Raises
        ------
        RuntimeError
            If the model is not fitted.
        """
        return _ARCHIVE(self, "archive_save", (path,), _ARCHIVE_CONTEXT)

    @classmethod
    @_native_query_method
    def load(cls, path, *, device=None):
        """Load a model written by `save`.

        `classes_` is rebuilt from the saved labels as `fit` builds it; a
        file whose stored classes disagree with its labels raises
        ``ValueError``.

        Parameters
        ----------
        path : str or path-like
            File written by `save`.
        device : {None, 'gpu', 'cpu'}, default None
            Where the loaded model runs, as the constructor's `device`. None
            uses this installation's device, 'cpu' runs on the CPU and 'gpu'
            requires a GPU installation. Other values raise ValueError.

        Returns
        -------
        KNeighborsClassifier
            A fitted model, ready for `predict`.
        """
        return _ARCHIVE(cls, "host_archive_load", (path, device), _ARCHIVE_CONTEXT)

    @_native_query_method
    def fit(self, X, y):
        """Store the training points and their labels.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training points; converted to float32.
            A float32 C-order `X` is kept by reference, not copied, as
            scikit-learn does: after changing it in place, call `fit` again.
        y : array-like of int, shape (n_samples,) or (n_samples, n_outputs)
            Integer class labels of any values (negative values and gaps are
            fine) within the int32 range. A 2-D `y` votes each column
            separately. Float labels raise ``ValueError``; cast them to int
            first (cuML requires int32 labels too).

        Returns
        -------
        self
        """
        return _NATIVE(self, "family_xn_knn_clf_fit", (None, X, y), _NATIVE_CONTEXT)


    @property
    def classes_(self):
        """Sorted unique labels seen at `fit`, as a list of ints; a list of
        such lists for a 2-D `y`."""
        return _NATIVE(self, "family_xn_knn_clf_classes", (), _NATIVE_CONTEXT)

    @_native_query_method
    def predict(self, X):
        """Predict the class of each query by neighbor vote.

        Parameters
        ----------
        X : array-like of shape (n_queries, n_features)
            Query points; converted to float32.

        Returns
        -------
        Array of int64, shape (n_queries,) or (n_queries, n_outputs)
            The voted labels, in the original label values; 2-D when `y`
            was 2-D.

        Raises
        ------
        ValueError
            If the model is not fitted, `X` has the wrong number of features,
            or `n_neighbors` exceeds the number of training samples.
        """
        return _NATIVE(self, "family_xn_knn_clf_predict", (None, X), _NATIVE_CONTEXT)


    @_native_query_method
    def predict_proba(self, X):
        """Return each query's vote fractions per class.

        Parameters
        ----------
        X : array-like of shape (n_queries, n_features)
            Query points; converted to float32.

        Returns
        -------
        Array of float32, shape (n_queries, n_classes), or a list of them
            Columns follow `classes_` order. For a 2-D `y`, one array per
            output, as cuML and scikit-learn return it.
        """
        return _NATIVE(self, "family_xn_knn_clf_predict_proba", (None, X), _NATIVE_CONTEXT)

    @_native_query_method
    def score(self, X, y, sample_weight=None):
        """Mean accuracy of ``predict(X)`` against ``y``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Test samples.
        y : array-like of shape (n_samples,)
            True labels.
        sample_weight : array-like of shape (n_samples,), default None
            Sample weights.

        Returns
        -------
        float
            Fraction of samples predicted correctly (weighted when
            ``sample_weight`` is given).
        """
        return _NATIVE(self, "family_xn_knn_clf_score", (None, X, y, sample_weight),
                       _NATIVE_CONTEXT)


# Maintainer notes (moved from the docstring): reference cuML's
# `KNeighborsRegressor` (`ML::knn_regress`, `regress_avg_kernel`,
# `src_prims/selection/knn.cuh:112-131`). The mean is a serial float32 fold
# per query in neighbor order, then one division by k; the same arithmetic
# in both numeric modes, with the seams flushed under NUMERIC_IDENTICAL
# (DEVIATION 542). weights='distance' is DEVIATION 556. float64 targets are
# cast to float32 as cuML does (convert_to_dtype=np.float32).
class KNeighborsRegressor(NearestNeighbors):
    """Regressor that averages the targets of the k nearest training points.

    Each prediction is the mean of the `n_neighbors` nearest targets, or with
    ``weights='distance'`` the weighted mean ``sum(w * y) / sum(w)`` with
    ``w = 1 / d``. Neighbor search is exact brute force, as in
    `NearestNeighbors`. Targets are converted to float32.

    Parameters
    ----------
    n_neighbors : int, default 5
        Number of neighbors averaged. Must be between 1 and the number of
        training samples.
    query_tile : int, default 0
        As in `NearestNeighbors`: memory use only, never the answer.
    weights : {'uniform', 'distance'} or None, default 'uniform'
        'uniform' (or ``None``) averages equally. 'distance' follows
        scikit-learn, including its rule for neighbors at distance exactly
        zero (they get weight 1, the rest of that row 0). A callable raises
        ``ValueError``, as does 'distance' with ``metric='inner_product'``.
    metric : str, default 'euclidean'
        As in `NearestNeighbors` with ``algorithm='brute'``.
    algorithm : {'brute', 'auto'}, default 'brute'
        Exact brute force. 'rbc' raises ``ValueError`` here; use
        ``NearestNeighbors(algorithm='rbc').kneighbors`` instead.
    p : float, default 2
        As in `NearestNeighbors`.
    leaf_size : int, default 30
        Accepted for scikit-learn compatibility; ignored. The search is exact
        brute force, so there is no tree whose leaves it would size.
    n_jobs : int or None, default None
        Accepted for scikit-learn compatibility; ignored. The work runs on the
        device, not in host worker processes.
    numeric_mode : {'identical', 'fast'}, optional
        As in `NearestNeighbors`.

    Attributes
    ----------
    outputs_2d_ : bool
        Whether `y` had more than one output column.
    n_samples_fit_ : int
        Number of training samples.
    n_features_in_ : int
        Number of features seen at `fit`.
    used_query_tile_ : int
        Query batch size the last prediction ran with.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> X = rng.random((1000, 8), dtype=np.float32)
    >>> y = X.sum(axis=1)
    >>> reg = mojolearn.KNeighborsRegressor(n_neighbors=5).fit(X, y)
    >>> pred = reg.predict(X[:10])
    """

    #: scikit-learn's estimator kind: `cross_val_score` stratifies a
    #: classifier's default folds, as scikit-learn's does.
    _estimator_type = "regressor"
    # Runs as a native member of a meta-estimator: (member family, kind) of
    # core/member_families.mojo (MEMBER_FAMILY_NEIGHBORS = 11) and core/neighbors_member.mojo.
    _mojolearn_member = (11, 1)

    def __init__(
        self,
        n_neighbors=5,
        query_tile=_DEFAULT_QUERY_TILE,
        *,
        weights="uniform",
        metric="euclidean",
        algorithm="brute",
        p=2,
        leaf_size=30,
        n_jobs=None,
        device=None,
    ):
        super().__init__(
            n_neighbors, query_tile, metric=metric, algorithm=algorithm, p=p,
            leaf_size=leaf_size, n_jobs=n_jobs, device=device
        )
        self.weights = weights
        self._y_cols = None

    _HAS_WEIGHTS = True

    # File members: the index and parameters `NearestNeighbors.save` writes,
    # `weights` and the `<f4` target columns the binding takes (`_y_cols`,
    # policy 6). The knn host inference lane, 2026-09-14.
    def save(self, path):
        """Save the fitted model to an ``.npz`` file.

        The file holds the training points, targets and parameters.
        `mojolearn.host_model(path)` can predict from it on a CPU with no
        GPU.

        Parameters
        ----------
        path : str or path-like
            Destination file.

        Raises
        ------
        RuntimeError
            If the model is not fitted.
        """
        return _ARCHIVE(self, "archive_save", (path,), _ARCHIVE_CONTEXT)

    @classmethod
    @_native_query_method
    def load(cls, path, *, device=None):
        """Load a model written by `save`.

        Parameters
        ----------
        path : str or path-like
            File written by `save`.
        device : {None, 'gpu', 'cpu'}, default None
            Where the loaded model runs, as the constructor's `device`. None
            uses this installation's device, 'cpu' runs on the CPU and 'gpu'
            requires a GPU installation. Other values raise ValueError.

        Returns
        -------
        KNeighborsRegressor
            A fitted model, ready for `predict`.
        """
        return _ARCHIVE(cls, "host_archive_load", (path, device), _ARCHIVE_CONTEXT)

    @_native_query_method
    def fit(self, X, y):
        """Store the training points and their targets.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training points; converted to float32.
            A float32 C-order `X` is kept by reference, not copied, as
            scikit-learn does: after changing it in place, call `fit` again.
        y : array-like, shape (n_samples,) or (n_samples, n_outputs)
            Numeric targets; converted to float32. A 2-D `y` is averaged
            column by column.

        Returns
        -------
        self
        """
        return _NATIVE(self, "family_xn_knn_reg_fit", (None, X, y), _NATIVE_CONTEXT)


    @_native_query_method
    def predict(self, X):
        """Predict each query's target from its neighbors.

        Parameters
        ----------
        X : array-like of shape (n_queries, n_features)
            Query points; converted to float32.

        Returns
        -------
        Array of float32, shape (n_queries,) or (n_queries, n_outputs)
            The (weighted) mean target; 2-D when `y` was 2-D.

        Raises
        ------
        ValueError
            If the model is not fitted, `X` has the wrong number of features,
            or `n_neighbors` exceeds the number of training samples.
        """
        return _NATIVE(self, "family_xn_knn_reg_predict", (None, X), _NATIVE_CONTEXT)

    @_native_query_method
    def score(self, X, y, sample_weight=None):
        """Coefficient of determination R^2 of ``predict(X)`` against ``y``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Test samples.
        y : array-like of shape (n_samples,) or (n_samples, n_outputs)
            True targets.
        sample_weight : array-like of shape (n_samples,), default None
            Sample weights.

        Returns
        -------
        float
            R^2, averaged uniformly over outputs; 1.0 is a perfect fit.
        """
        return _NATIVE(self, "family_xn_knn_reg_score",
                       (None, X, y, sample_weight, None), _NATIVE_CONTEXT)


# Maintainer notes (moved from the docstring):
# - The index is cuVS's random ball cover (`neighbors/impl/ball_cover/`),
#   which DBSCAN uses for its eps neighborhood. Exactness is asserted by
#   `neighbors/checks/radius_check.mojo` against a host brute-force oracle
#   per cell; the per-metric gate is `pixi run
#   check-ball-cover-knn-identical`. Metric refusals and their reasons live
#   in `knn_rbc_metric_resolve` (neighbors/neighbors_knn_run.mojo).
# - The distances are recomputed, not stored by the search: a separate pass
#   walks the finished neighbor list (`neighbors/checks/
#   radius_distances.mojo` carries the argument that the value is the same;
#   under `identical` the check asserts it bit for bit).
# - sort_results: the device returns each row in ascending index order under
#   `identical` (DEVIATION 551), so a stable sort by distance gives
#   (distance, index) order with the tie-break free. The sort is the
#   segmented device sort `xn_p2m_row_sort`.
# - Two calls cross the boundary per query (count, then fill), because the
#   output size is not a function of the inputs; the ball cover is built in
#   each (`neighbors/estimator.mojo`).
class RadiusNeighbors(_NumericModeMixin):
    """Find every fitted point within a radius of each query.

    Returns scikit-learn's `radius_neighbors` shape: a ragged
    ``(distances, indices)`` pair with one variable-length array per query.
    The search runs over a random ball cover index (neither brute force nor
    one of scikit-learn's trees) and returns the exact set: its pruning is a
    triangle-inequality bound, not an approximation. Input is converted to
    float32.

    Parameters
    ----------
    radius : float, default 1.0
        Default search radius; must be positive and finite.
    metric : str, default 'euclidean'
        Any distance that satisfies the triangle inequality:
        'euclidean'/'l2', 'manhattan'/'l1'/'cityblock'/'taxicab',
        'chebyshev'/'linf' and 'minkowski'/'lp' with ``p >= 1``. 'cosine',
        'sqeuclidean', Minkowski with ``p < 1`` and other names raise
        ``ValueError``, because the index would silently miss neighbors
        under them. For squared Euclidean, use 'euclidean' and square the
        distances. For molecular fingerprints, searched by brute force:
        'tanimoto' (also named 'jaccard'), the Tanimoto distance
        ``1 - |a & b| / |a | b|`` on bit-packed rows (an integer array, for
        example ``numpy.packbits(bits, axis=1)``; kept as given, never
        converted to float32) or on boolean rows with one column per bit,
        and 'minmax', ``1 - sum(min(a, b)) / sum(max(a, b))`` on
        non-negative counts. Two rows with no bit set (or all-zero counts)
        are at distance 0. A model fitted on these metrics cannot be saved
        with `save`.
    algorithm : {'auto', 'rbc', 'brute'}, default 'auto'
        Under the Minkowski-family metrics, both 'auto' and 'rbc' mean the
        random ball cover, and 'brute', 'kd_tree' and 'ball_tree'
        raise ``ValueError``, since they would name a different algorithm.
        Under 'tanimoto', 'jaccard' and 'minmax', 'auto' and 'brute' mean
        brute force and the other names raise ``ValueError``.
    p : float, default 2
        Minkowski exponent, read only by ``metric='minkowski'`` (or 'lp');
        must be finite and at least 1. Under any other metric, a value other
        than 2 raises ``ValueError``.
    numeric_mode : {'identical', 'fast'}, optional
        Numeric mode for this estimator; ``None`` uses the process default
        (`mojolearn.set_numeric_mode`). 'fast' is available on Apple GPUs
        only.

    Attributes
    ----------
    n_samples_fit_ : int
        Number of fitted samples.
    n_features_in_ : int
        Number of features seen at `fit`.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> X = np.random.default_rng(0).random((1000, 8), dtype=np.float32)
    >>> rn = mojolearn.RadiusNeighbors(radius=0.5).fit(X)
    >>> distances, indices = rn.radius_neighbors(X[:10], sort_results=True)
    >>> len(indices)
    10

    Molecules within a Tanimoto distance of 0.6 on packed fingerprints:

    >>> bits = np.random.default_rng(0).random((500, 2048)) < 0.05
    >>> fps = np.packbits(bits, axis=1)
    >>> rn = mojolearn.RadiusNeighbors(radius=0.6, metric="tanimoto").fit(fps)
    >>> distances, indices = rn.radius_neighbors(fps[:2], sort_results=True)
    """

    _BINDING = "_mojolearn"

    #: This class takes `device=`: its doors take every compiled module from the
    #: estimator's device route, and the check builds its other side as the same
    #: estimator on the other device, in this process (`_check_both.on_device`).
    _mojolearn_device = True
    # A native member that fits and exports its points (core/neighbors_member.mojo kind 3, lane
    # mf-member8). No predict, no coef_ or feature_importances_.
    _mojolearn_member = (11, 3)

    def __init__(
        self,
        radius=1.0,
        *,
        metric="euclidean",
        algorithm="auto",
        p=2,
        device=None,
    ):
        self.radius = radius
        self.metric = metric
        self.algorithm = algorithm
        self.p = p
        self._index = None
        self._metric_value = None
        self._metric_arg = None
        self.device = device

    def _check_refusals(self):
        """Every refusal is BY NAME with the reason, raised at fit.

        NOT THE BRUTE-FORCE TABLE, AND NOT THE OLD EUCLIDEAN-ONLY LIST EITHER.
        Until 2026-09-01 this admitted `euclidean`, `l2` and
        `minkowski` at p = 2 and refused everything else, with a correct
        reason attached: the pruning here IS the triangle inequality on the
        landmark radii, so admitting a non-metric returns a plausible,
        WRONG, silently pruned answer rather than a slow one. That argument
        is kept and it decides the width: it covers cosine and Lp at p < 1
        and `sqeuclidean`, and it does NOT cover Minkowski at p >= 1, which
        is a true metric (that is Minkowski's inequality). So Manhattan,
        Chebyshev and every Lp at p >= 1 are admitted now, and
        `neighbors/checks/ball_cover_knn_check.mojo` gates each of them
        against a host brute force per row with no tolerance.
        `knn_rbc_metric_resolve` (neighbors/neighbors_knn_run.mojo) holds
        the table and every refusal message.
        """
        # Native (bindings/host_archive_native_door.mojo
        # `host_archive_radius_refusals`), the check `fit` and `load` run.
        _NATIVE(self, "family_xn_radius_refusals", (), _NATIVE_CONTEXT)

    # The ball cover is not built at fit, a known cost rather than an
    # oversight: `neighbors/estimator.mojo`'s RADIUS NEIGHBOURS banner
    # records it.
    @_native_query_method
    def fit(self, X, y=None):
        """Store the points to search.

        Parameter checks run here, so an unsupported metric, algorithm, `p`
        or radius raises ``ValueError`` before any search. The ball cover
        index is built at each `radius_neighbors` call, not here.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Points to search; converted to float32. Under a fingerprint
            metric, the fingerprint rows as described under `metric`.
        y : ignored
            Accepted for scikit-learn compatibility.

        Returns
        -------
        self
        """
        return _NATIVE(self, "family_xn_radius_fit", (X, y), _NATIVE_CONTEXT)

    def save(self, path):
        """Save the fitted model to an ``.npz`` file.

        The file holds the float32 points as fitted and the parameters
        (`radius`, `metric`, `p`, `algorithm`, numeric mode).
        `mojolearn.host_model(path)` can answer `radius_neighbors` from it on
        a CPU with no GPU.

        Parameters
        ----------
        path : str or path-like
            Destination file.

        Raises
        ------
        RuntimeError
            If the model is not fitted.
        """
        return _ARCHIVE(self, "archive_save", (path,), _ARCHIVE_CONTEXT)

    @classmethod
    @_native_query_method
    def load(cls, path, *, device=None):
        """Load a model written by `save`.

        Arrays are read at their saved dtypes and never cast. Parameters
        `fit` would refuse raise ``ValueError`` here too.

        Parameters
        ----------
        path : str or path-like
            File written by `save`.
        device : {None, 'gpu', 'cpu'}, default None
            Where the loaded model runs, as the constructor's `device`. None
            uses this installation's device, 'cpu' runs on the CPU and 'gpu'
            requires a GPU installation. Other values raise ValueError.

        Returns
        -------
        RadiusNeighbors
            A fitted model, ready for `radius_neighbors`.
        """
        return _ARCHIVE(cls, "host_archive_load", (path, device), _ARCHIVE_CONTEXT)

    # DEVIATION 2375: the containers are Python lists of Arrays, where they
    # were object-dtype ndarrays of ndarrays. The self-edge under X=None is
    # kept because the ball cover returns it, DBSCAN counts on it, and
    # dropping it would make this surface disagree with the CSR every other
    # consumer sees.
    @_native_query_method
    def radius_neighbors(
        self, X=None, radius=None, return_distance=True, sort_results=False
    ):
        """Find the fitted points within `radius` of each query.

        `X=None` queries the fitted points against themselves, as in
        scikit-learn. Unlike scikit-learn, each point is then included in
        its own neighbor list.

        Parameters
        ----------
        X : array-like of shape (n_queries, n_features), optional
            Query points; converted to float32. ``None`` uses the fitted
            points.
        radius : float, optional
            Search radius for this call; defaults to the constructor's
            `radius`. Must be positive and finite.
        return_distance : bool, default True
            Return the distances as well as the indices.
        sort_results : bool, default False
            Sort each row by increasing distance. Requires
            ``return_distance=True``. Under the 'identical' mode, rows come
            in ascending index order, so sorted rows break distance ties by
            the lower index.

        Returns
        -------
        distances : list of Array, float32
            One 1-D array per query. Returned only when `return_distance` is
            True.
        indices : list of Array, int64
            One 1-D array per query of row indices into the fitted data.
            Rows have different lengths, so these are Python lists rather
            than a rectangular array: indexing with ``[i]`` and ``len()``
            work, ``np.asarray`` on the list does not give a 2-D block.

        Raises
        ------
        ValueError
            If the model is not fitted, the radius is invalid, `X` has the
            wrong number of features, or ``sort_results=True`` with
            ``return_distance=False``.
        """
        return _NATIVE_QUERY(self, "radius_neighbors", (X, radius, return_distance, sort_results), _QUERY_CONTEXT)


_native_archive_bridge.register(
    RadiusNeighbors, _RADIUS_FORMAT, (
        # a fingerprint fit holds `_fp_index`, never `_index`: its reason is read only when this step
        # refuses (lane chem-graph-3, as the k-NN schema's)
        ("need_set", "_index", "RuntimeError", "this estimator is not fitted yet", "_fp_index",
         "mojolearn: save does not store a model fitted on a fingerprint metric ('tanimoto', 'jaccard', "
         "'minmax'); keep the fingerprints and call fit again"),
        *_native_archive_bridge.head(_RADIUS_FORMAT),
        ("str", "metric", "metric"),
        ("str", "algorithm", "algorithm"),
        ("f8", "radius", (("float", "radius"),)),
        ("f8", "p", (("float", "p"),)),
        ("array", "index", "_index"),
        ("i8", "meta", (("int", "n_features_in_"), ("int", "n_samples_fit_"))),
    ),
    native="radius",  # `save` runs core/native_archive_writer.mojo `native_archive_radius_members`
)


# Maintainer notes (lane radius-est-1, 2026-11-29): scikit-learn's
# RadiusNeighborsClassifier / RadiusNeighborsRegressor on the EXISTING
# radius search (RadiusNeighbors' fit and `_radius`, bindings/
# radius_estimators_door.mojo); the vote / average is
# neighbors/radius_vote.mojo, one launch over every query row. They hold the
# k-NN classes' labels (`_y_cols`, `_classes_list`, `_label_names`) plus the
# fit-time class codes the vote reads. No `save`: scikit-learn's classes have
# none, and pickling keeps the fitted state.
class _RadiusEstimatorBase(_NumericModeMixin):
    _BINDING = "_mojolearn"
    _mojolearn_device = True

    def __init__(self, radius=1.0, *, weights="uniform", algorithm="auto", leaf_size=30, p=2,
                 metric="minkowski", metric_params=None, n_jobs=None, device=None):
        self.radius = radius
        self.weights = weights
        self.algorithm = algorithm
        self.leaf_size = leaf_size
        self.p = p
        self.metric = metric
        self.metric_params = metric_params
        self.n_jobs = n_jobs
        self._index = None
        self._metric_value = None
        self._metric_arg = None
        self.device = device

    @_native_query_method
    def radius_neighbors(self, X=None, radius=None, return_distance=True, sort_results=False):
        """Find the training points within `radius` of each query.

        Parameters
        ----------
        X : array-like of shape (n_queries, n_features), optional
            Query points. ``None`` queries the training points, each left out
            of its own neighbors.
        radius : float, optional
            Search radius; defaults to the constructor's `radius`.
        return_distance : bool, default True
            Return the distances as well as the indices.
        sort_results : bool, default False
            Sort each row by increasing distance (ties by the lower index).
            Requires ``return_distance=True``.

        Returns
        -------
        neigh_dist : ndarray of shape (n_queries,) of object
            One float32 array of distances per query (only when
            `return_distance` is True).
        neigh_ind : ndarray of shape (n_queries,) of object
            One int64 array of training row indices per query.
        """
        return _NATIVE_QUERY(self, "rn_neighbors", (X, radius, return_distance, sort_results), _QUERY_CONTEXT)

    @_native_query_method
    def radius_neighbors_graph(self, X=None, radius=None, mode="connectivity", sort_results=False):
        """The neighbors within `radius` of each query as a CSR graph, as
        `NearestNeighbors.radius_neighbors_graph`.

        Parameters
        ----------
        X : array-like of shape (n_queries, n_features), optional
            Query points; ``None`` uses the training points.
        radius : float, optional
            Search radius; defaults to the constructor's `radius`.
        mode : {'connectivity', 'distance'}, default 'connectivity'
            1.0 or the distance for every neighbor.
        sort_results : bool, default False
            Store each row's entries by increasing distance.

        Returns
        -------
        graph : CSR graph of shape (n_queries, n_samples_fit_)
            ``indptr``, ``indices`` (int32), ``data`` (float32), ``shape``
            and ``format == "csr"``.
        """
        return _NATIVE_QUERY(self, "rn_graph", (X, radius, mode, sort_results), _QUERY_CONTEXT)




class RadiusNeighborsClassifier(_RadiusEstimatorBase):
    """Classifier that votes among the training points within a radius.

    Each query's class is decided by the training points within `radius` of
    it, as scikit-learn's ``RadiusNeighborsClassifier``: the class with the
    largest (weighted) share wins, a tie going to the lowest class in sorted
    order. The search is exact. Probabilities are float32.

    Parameters
    ----------
    radius : float, default 1.0
        Range of the neighbor search; must be positive and finite.
    weights : {'uniform', 'distance'} or None, default 'uniform'
        'uniform' (or ``None``) weights every neighbor equally. 'distance'
        weights a neighbor by ``1 / d``; when a query has neighbors at
        distance exactly zero, those get weight 1 and the rest of that row 0,
        as in scikit-learn. A callable raises ``ValueError``: a Python
        function cannot run inside the compiled vote.
    algorithm : {'auto', 'ball_tree', 'kd_tree', 'brute'}, default 'auto'
        Accepted for scikit-learn compatibility. Every value runs the same
        exact search (a random ball cover; brute force under the fingerprint
        metrics) and returns the same neighbors.
    leaf_size : int, default 30
        Accepted for scikit-learn compatibility; no tree is built, so it is
        not read.
    p : float, default 2
        Minkowski exponent, read by ``metric='minkowski'`` (or 'lp'); must
        be finite and at least 1. Under any other metric a value other than
        2 raises ``ValueError``.
    metric : str, default 'minkowski'
        A true metric: 'minkowski'/'lp', 'euclidean'/'l2',
        'manhattan'/'l1'/'cityblock'/'taxicab', 'chebyshev'/'linf'; or a
        molecular fingerprint metric, 'tanimoto' (also 'jaccard') on
        bit-packed integer rows or boolean rows, 'minmax' on non-negative
        counts. Other names and callables raise ``ValueError``. Unlike
        scikit-learn, 'minkowski' with ``p=2`` runs the Minkowski
        computation rather than switching to Euclidean; the two agree to a
        few units in the last place.
    metric_params : dict or None, default None
        Accepted for scikit-learn compatibility. No metric here takes extra
        keywords, so a non-empty dict raises ``ValueError`` (pass the
        Minkowski exponent as `p`).
    n_jobs : int or None, default None
        Accepted for scikit-learn compatibility; not read. The work runs on
        the device, or across every CPU core on the CPU.
    device : {None, 'gpu', 'cpu'}, default None
        Where the estimator runs. None uses this installation's device.
    outlier_label : int, str, 'most_frequent', list or None, default None
        The label of a query with no training point within `radius`. None
        raises ``ValueError`` naming such queries; 'most_frequent' takes the
        most frequent training label of each output; a list gives one label
        per output. A label that is not a training class is returned by
        `predict` with all-zero probabilities and a ``UserWarning``, as in
        scikit-learn.

    Attributes
    ----------
    classes_ : list
        Sorted unique labels per output (a list of lists for a 2-D `y`).
    outlier_label_ : list or None
        The outlier label of each output.
    outputs_2d_ : bool
        Whether `y` had more than one output column.
    effective_metric_ : str
        The metric used: 'euclidean' for 'minkowski' with ``p=2``,
        'manhattan' with ``p=1``.
    effective_metric_params_ : dict
        ``{'p': p}`` for 'minkowski' at any other `p`, else empty.
    n_samples_fit_ : int
        Number of training samples.
    n_features_in_ : int
        Number of features seen at `fit`.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> X = np.array([[0.0], [1.0], [2.0], [3.0]], dtype=np.float32)
    >>> y = np.array([0, 0, 1, 1])
    >>> clf = mojolearn.RadiusNeighborsClassifier(radius=1.0).fit(X, y)
    >>> labels = clf.predict(np.array([[1.5]], dtype=np.float32))  # [0]
    >>> proba = clf.predict_proba(np.array([[1.0]], dtype=np.float32))  # [[0.667, 0.333]]
    """

    _estimator_type = "classifier"

    def __init__(self, radius=1.0, *, weights="uniform", algorithm="auto", leaf_size=30, p=2,
                 metric="minkowski", outlier_label=None, metric_params=None, n_jobs=None, device=None):
        super().__init__(radius, weights=weights, algorithm=algorithm, leaf_size=leaf_size, p=p, metric=metric,
                         metric_params=metric_params, n_jobs=n_jobs, device=device)
        self.outlier_label = outlier_label

    @_native_query_method
    def fit(self, X, y):
        """Store the training points and their labels.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training points; converted to float32 (fingerprints under
            'tanimoto', 'jaccard' or 'minmax' are read as `metric` says).
        y : array-like of shape (n_samples,) or (n_samples, n_outputs)
            Integer or str class labels (str labels for a 1-D `y` only).

        Returns
        -------
        self
        """
        return _NATIVE(self, "family_xn_rn_clf_fit", (None, X, y), _NATIVE_CONTEXT)

    @property
    def classes_(self):
        """Sorted unique labels seen at `fit`."""
        return _NATIVE(self, "family_xn_knn_clf_classes", (), _NATIVE_CONTEXT)

    @_native_query_method
    def predict(self, X):
        """Predict the class of each query from its neighbors within `radius`.

        Parameters
        ----------
        X : array-like of shape (n_queries, n_features) or None
            Query points. ``None`` predicts the training points, each left
            out of its own neighbors.

        Returns
        -------
        Array of shape (n_queries,) or (n_queries, n_outputs)
            The voted labels (int64, or the str labels of `y`).

        Raises
        ------
        ValueError
            If a query has no neighbor within `radius` and `outlier_label`
            is None.
        """
        return _NATIVE_QUERY(self, "rn_predict", (X, True), _QUERY_CONTEXT)

    @_native_query_method
    def predict_proba(self, X):
        """Each query's class shares among its neighbors within `radius`.

        Parameters
        ----------
        X : array-like of shape (n_queries, n_features) or None
            Query points; ``None`` uses the training points, each left out
            of its own neighbors.

        Returns
        -------
        Array of float32, shape (n_queries, n_classes), or a list of them
            Columns follow `classes_`; one array per output for a 2-D `y`.
        """
        return _NATIVE_QUERY(self, "rn_predict_proba", (X, True), _QUERY_CONTEXT)

    @_native_query_method
    def score(self, X, y, sample_weight=None):
        """Mean accuracy of ``predict(X)`` against ``y``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Test samples.
        y : array-like of shape (n_samples,)
            True labels.
        sample_weight : array-like of shape (n_samples,), default None
            Sample weights.

        Returns
        -------
        float
        """
        return _NATIVE_QUERY(self, "rn_score", (X, y, sample_weight, True), _QUERY_CONTEXT)


class RadiusNeighborsRegressor(_RadiusEstimatorBase):
    """Regressor that averages the targets of the training points within a radius.

    Each prediction is the mean target of the training points within
    `radius` of the query, or with ``weights='distance'`` the weighted mean
    ``sum(w * y) / sum(w)``, ``w = 1 / d``, as scikit-learn's
    ``RadiusNeighborsRegressor``. A query with no neighbor is predicted as
    NaN, with a ``UserWarning``. Targets and predictions are float32.

    Parameters
    ----------
    radius : float, default 1.0
        Range of the neighbor search; must be positive and finite.
    weights : {'uniform', 'distance'} or None, default 'uniform'
        'uniform' (or ``None``) weights every neighbor equally. 'distance'
        weights a neighbor by ``1 / d``; when a query has neighbors at
        distance exactly zero, those get weight 1 and the rest of that row 0,
        as in scikit-learn. A callable raises ``ValueError``: a Python
        function cannot run inside the compiled vote.
    algorithm : {'auto', 'ball_tree', 'kd_tree', 'brute'}, default 'auto'
        Accepted for scikit-learn compatibility. Every value runs the same
        exact search (a random ball cover; brute force under the fingerprint
        metrics) and returns the same neighbors.
    leaf_size : int, default 30
        Accepted for scikit-learn compatibility; no tree is built, so it is
        not read.
    p : float, default 2
        Minkowski exponent, read by ``metric='minkowski'`` (or 'lp'); must
        be finite and at least 1. Under any other metric a value other than
        2 raises ``ValueError``.
    metric : str, default 'minkowski'
        A true metric: 'minkowski'/'lp', 'euclidean'/'l2',
        'manhattan'/'l1'/'cityblock'/'taxicab', 'chebyshev'/'linf'; or a
        molecular fingerprint metric, 'tanimoto' (also 'jaccard') on
        bit-packed integer rows or boolean rows, 'minmax' on non-negative
        counts. Other names and callables raise ``ValueError``. Unlike
        scikit-learn, 'minkowski' with ``p=2`` runs the Minkowski
        computation rather than switching to Euclidean; the two agree to a
        few units in the last place.
    metric_params : dict or None, default None
        Accepted for scikit-learn compatibility. No metric here takes extra
        keywords, so a non-empty dict raises ``ValueError`` (pass the
        Minkowski exponent as `p`).
    n_jobs : int or None, default None
        Accepted for scikit-learn compatibility; not read. The work runs on
        the device, or across every CPU core on the CPU.
    device : {None, 'gpu', 'cpu'}, default None
        Where the estimator runs. None uses this installation's device.

    Attributes
    ----------
    outputs_2d_ : bool
        Whether `y` had more than one output column.
    effective_metric_ : str
        The metric used ('euclidean' for 'minkowski' with ``p=2``).
    effective_metric_params_ : dict
        ``{'p': p}`` for 'minkowski' at any other `p`, else empty.
    n_samples_fit_ : int
        Number of training samples.
    n_features_in_ : int
        Number of features seen at `fit`.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> X = np.array([[0.0], [1.0], [2.0], [3.0]], dtype=np.float32)
    >>> y = np.array([0.0, 0.0, 1.0, 1.0])
    >>> reg = mojolearn.RadiusNeighborsRegressor(radius=1.0).fit(X, y)
    >>> pred = reg.predict(np.array([[1.5]], dtype=np.float32))  # [0.5]
    """

    _estimator_type = "regressor"

    @_native_query_method
    def fit(self, X, y):
        """Store the training points and their targets.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training points (fingerprints as `metric` says).
        y : array-like of shape (n_samples,) or (n_samples, n_outputs)
            Numeric targets; converted to float32.

        Returns
        -------
        self
        """
        return _NATIVE(self, "family_xn_rn_reg_fit", (None, X, y), _NATIVE_CONTEXT)

    @_native_query_method
    def predict(self, X):
        """Predict each query's target from its neighbors within `radius`.

        Parameters
        ----------
        X : array-like of shape (n_queries, n_features) or None
            Query points; ``None`` predicts the training points, each left
            out of its own neighbors.

        Returns
        -------
        Array of float32, shape (n_queries,) or (n_queries, n_outputs)
            NaN for a query with no neighbor within `radius`.
        """
        return _NATIVE_QUERY(self, "rn_predict", (X, False), _QUERY_CONTEXT)

    @_native_query_method
    def score(self, X, y, sample_weight=None):
        """Coefficient of determination R^2 of ``predict(X)`` against ``y``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Test samples.
        y : array-like of shape (n_samples,) or (n_samples, n_outputs)
            True targets.
        sample_weight : array-like of shape (n_samples,), default None
            Sample weights.

        Returns
        -------
        float
        """
        return _NATIVE_QUERY(self, "rn_score", (X, y, sample_weight, False), _QUERY_CONTEXT)


# The k-NN classes the native refusals tell apart from NearestNeighbors
# (`isinstance(self, (KNeighborsClassifier, KNeighborsRegressor))`).
_native_family_bridge.tables(family_xn_knn_classes=(KNeighborsClassifier, KNeighborsRegressor))


def _knn_schema(*extra, require=()):
    """The k-NN save schema (the 0.8.55 `_knn_arrays` members, in order):
    the refusals of the class's `save`, the head, the names, `p`, the index
    and `meta` [n_features_in_, n_samples_fit_, n_neighbors, query_tile,
    outputs_2d, n_outputs], then the class's own members."""
    return (
        *require,
        # a fingerprint fit (metric tanimoto / jaccard / minmax) holds `_fp_index`, never `_index`: its
        # reason is read only when this step refuses (lane chem-graph-2)
        ("need_set", "_index", "RuntimeError", "this estimator is not fitted yet", "_fp_index",
         "mojolearn: save does not store a model fitted on a fingerprint metric ('tanimoto', 'jaccard', "
         "'minmax'); keep the fingerprints and call fit again"),
        *_native_archive_bridge.head(_KNN_FORMAT),
        ("str", "metric", "metric"),
        ("str", "algorithm", "algorithm"),
        ("when_none", "weights", (("format", "weights", "uniform"),)),
        ("when_set", "weights", (("str", "weights", "weights"),)),
        ("f8", "p", (("float", "p"),)),
        ("array", "index", "_index"),
        ("i8", "meta", (("int", "n_features_in_"), ("int", "n_samples_fit_"), ("int", "n_neighbors"),
                        ("int", "query_tile"), ("bool_or", "outputs_2d_", False),
                        ("none_or", "_y_cols", 1, ("dim", "_y_cols", 0)) if extra else ("const", 1))),
        *extra,
    )


_native_archive_bridge.register(NearestNeighbors, _KNN_FORMAT, _knn_schema(), native="knn")
_native_archive_bridge.register(KNeighborsClassifier, _KNN_FORMAT, _knn_schema(
    ("array", "y_cols", "_y_cols"),
    ("flatten", "classes", "class_counts", "<i8", "_classes_list"),
    require=(("need_set", "_y_cols", "RuntimeError", "this estimator is not fitted yet"),
             ("refuse_set", "_label_names", "ValueError",
              "mojolearn: save stores integer class labels; this model was fit on str labels")),
), native="knn_classifier")
_native_archive_bridge.register(KNeighborsRegressor, _KNN_FORMAT, _knn_schema(
    ("array", "y_cols", "_y_cols"),
    require=(("need_set", "_y_cols", "RuntimeError", "this estimator is not fitted yet"),),
), native="knn_regressor")  # the three k-NN classes: core `native_archive_knn_members`
# The device index is released by the native finalizer, through the
# minting binding's `knn_index_release`; the handle lives in the holder
# dictionary `_resident_holder["index"]`.
_native_archive_bridge.lifetime(NearestNeighbors, "knn_index_release", "_resident_holder")


# Runtime binding selection belongs to the native family owner. Connected
# before the query owner below, which gives each connected module (this
# installation's device and the CPU module of device="cpu") its query alias.
# The regressors' `score` reads the score binding (`_mojolearn_score`,
# bindings/mcls_cluster_door.mojo `mcls_score_r2`); lane untangle-bridges
# (2026-12-02) dropped `_mojolearn_metrics` here, which only that score read,
# so a k-NN lane no longer loads the metrics family.
_native_family_bridge.connect_bindings("_mojolearn", "_mojolearn_x_neighbors", "_mojolearn_score")

# The query context below is a copy of the shared context taken now; the radius regressor's `score` runs a 2-D
# target's R^2 (or any non-default option) on the x_metrics program, which reads the metrics tables
# (`family_metrics_prog_context`, `family_metrics_undefined`) from that copy. `_metrics_common` writes them at its
# import, which the estimator hub runs only after this module, so it is imported first (no extra module load: the
# hub imports it for every estimator; lane TFIX2-NEIGH, the sibling of PLS score's missing tables).
from . import _metrics_common  # noqa: E402,F401 - its import writes the metrics tables into the shared context
from ._native_neighbor_queries import connect as _connect_queries
_NATIVE_QUERY, _QUERY_CONTEXT = _connect_queries(
    {NearestNeighbors: "knn", KNeighborsClassifier: "knn", KNeighborsRegressor: "knn", RadiusNeighbors: "radius",
     # lane radius-est-1: the radius estimators query and fit as RadiusNeighbors does
     RadiusNeighborsClassifier: "radius", RadiusNeighborsRegressor: "radius"},
    _NATIVE_CONTEXT, _ARCHIVE_CONTEXT, ("base", "sort"))
# RadiusNeighborsClassifier keeps the same label owners; its `classes_` is answered by the attribute door
# (bindings/neighbor_query_native_door.mojo), not its property (smoke2-trees-neighbors, 2026-11-30)
_QUERY_CONTEXT["neighbor_query_classifier_classes"] = {KNeighborsClassifier: True, RadiusNeighborsClassifier: True}
# Radius fit and query read settings through the same connected native owner.
_native_family_bridge.tables(family_xn_radius_attributes=_QUERY_CONTEXT)

# scikit-learn keeps more estimators in this module than it defines; they resolve from
# the package at first use (`_sklearn_modules`), so `from mojolearn.neighbors import ...`
# takes the same names as scikit-learn's module.
from ._sklearn_modules import LAYOUT as _SKLEARN_LAYOUT, lazy_exports as _lazy_exports  # noqa: E402
__getattr__ = _lazy_exports("neighbors")
