# SPDX-License-Identifier: Apache-2.0
"""Python surface for the supported dense, Euclidean UMAP slice."""


from . import _native_archive_bridge, _native_family_bridge

from ._mode import NumericModeMixin
from ._feature_names import names_rule, PREFIXED


#: The saved-model format tag (`UMAP.save`, lane/inference-forecast-umap-pca).
_UMAP_FORMAT = "mojolearn-umap-1"

# The compiled saved-model owner, connected once at import: `save` and
# `load` are one native call each (bindings/archive_schema_native_door.mojo
# writes the schema registered after the class; host_archive_native.mojo
# `host_archive_umap` builds the loaded model).
_ARCHIVE, _ARCHIVE_CONTEXT = _native_archive_bridge.connect()
# The compiled family owner, connected once at import: `fit`,
# `fit_transform` and `transform` are one native call each
# (bindings/mani_umap_native_door.mojo).
from . import _native_runtime_manifold_bridge
_NATIVE, _NATIVE_CONTEXT = _native_runtime_manifold_bridge.connect("_mojolearn_x_decomp", "_mojolearn_umap")


#: scikit-learn / umap-learn metric names -> the kNN's cuVS DistanceType
#: (-1 is the legacy euclidean sentinel, so a euclidean fit keeps its bits).
_METRICS = {
    "euclidean": -1, "l2": -1,
    "sqeuclidean": 0,
    "cosine": 2,
    "manhattan": 3, "l1": 3, "cityblock": 3, "taxicab": 3,
    "chebyshev": 7, "linf": 7, "linfinity": 7, "infinity": 7,
    "minkowski": 9,
}


# Maintainer notes (moved from the docstring):
# - Option parity (lane/algos-decomp, 2026-09-27): n_components 2 and 3 keep
#   their bits; the others run the run-time-dimension optimizer (DEVIATION
#   5322); local_connectivity uses umap-learn's rho interpolation (DEVIATION
#   5323); supervised fit (DEVIATION 5324).
# - Spectral initialization uses at most 20 Lanczos basis vectors for 2D/3D.
# - transform has its own qualification requirements; fit certificates do not
#   certify transform or reference RNG bits.
# - Batch independence of transform: lane/umap-batch-fix (2026-09-16), see
#   umap/transform.mojo and the note above `save`.
# - embedding_ and returned embeddings are `_array.Array`s (DEVIATION 2370;
#   they were ndarrays). The private training copies are plain copies rather
#   than read-only views: an Array has no `setflags`, and nothing outside this
#   instance holds them.
class UMAP(NumericModeMixin):
    """Uniform Manifold Approximation and Projection (UMAP) embedding.

    Builds a fuzzy nearest-neighbor graph of the training rows, with exact
    neighbor search by default, then optimizes a low-dimensional layout. Input is a dense
    array converted to C-order float32. The neighbor graph is stored in CSR
    form, so memory grows linearly with ``n_samples`` for a bounded
    ``n_neighbors``; the exact neighbor search still compares every pair of
    rows (``neighbors='ivf'`` compares each row with a few k-means lists of
    rows instead). Parameters follow umap-learn; defaults that differ are
    ``n_epochs=None`` (200 epochs) and ``random_state=0``.

    At least ``2 * n_components + 4`` samples are needed for the spectral
    initialization. As in umap-learn, a fit of one row returns a zero
    embedding of shape ``(1, n_components)`` without building a graph, and
    ``transform`` of such a model raises ``ValueError``.

    Parameters
    ----------
    n_neighbors : int, default 15
        Size of the local neighborhood; at least 2. When it is not smaller
        than the number of training rows, ``fit`` uses ``n_samples - 1``
        and raises a ``UserWarning``, as umap-learn does; the value used is
        ``_n_neighbors``. One difference: the neighbor graph needs each row
        and at least one other, so a fit of two rows uses 2 where umap-learn
        uses 1 (and warns only when ``n_neighbors`` is above 2).
    n_components : int, default 2
        Dimension of the embedding, 1 to 32.
    min_dist : float, default 0.1
        Minimum distance between embedded points; ``0 <= min_dist <= spread``.
        Scanpy's ``tl.umap`` uses 0.5, while the default here is 0.1
        (umap-learn's and cuML's); pass ``min_dist=0.5`` to match Scanpy.
    spread : float, default 1.0
        Scale of the embedded points; must be positive.
    n_epochs : int or None, default None
        Number of optimization epochs; None uses 200.
    random_state : int, default 0
        Seed for the optimizer and random initialization; a nonnegative
        integer.
    set_op_mix_ratio : float, default 1.0
        Mix between fuzzy union (1.0) and fuzzy intersection (0.0), in [0, 1].
    local_connectivity : float, default 1.0
        Number of nearest neighbors assumed locally connected; any value
        ``>= 0`` (umap-learn's interpolation for fractional values).
    metric : str, default "euclidean"
        Input distance: ``"euclidean"`` (``"l2"``), ``"sqeuclidean"``,
        ``"cosine"``, ``"manhattan"`` (``"l1"``, ``"cityblock"``,
        ``"taxicab"``), ``"chebyshev"`` (``"linf"``, ``"linfinity"``,
        ``"infinity"``) or ``"minkowski"``; ``"precomputed"`` takes k-NN
        distances through ``fit``'s ``graph``. A callable or any other name
        raises ``ValueError``.
    init : {"spectral", "multi_component", "random", "pca"} or array, default "spectral"
        Initial layout. ``"spectral"`` uses the leading eigenvectors of the
        neighbor graph, solved as one graph, as cuML's spectral start does.
        ``"multi_component"`` is umap-learn's spectral start for a neighbor
        graph that is not connected (its ``multi_component_layout``): the
        connected components of the graph are found first, each one large
        enough gets a spectral layout of its own, and the components are
        placed apart from each other; a component of fewer than
        ``2 * n_components`` rows is placed at random around its position.
        On a connected graph it returns the ``"spectral"`` layout. Use it
        when the data falls into separate groups with no neighbors in
        common; it takes extra time to find the components. A
        ``UserWarning`` reports any component whose eigenvectors could not
        be found and that was placed at random. ``"random"`` draws
        uniform(-10, 10); ``"pca"`` is umap-learn's scaled PCA plus
        N(0, 1e-4) noise; an array must have shape
        ``(n_samples, n_components)`` and be finite.
    learning_rate : float, default 1.0
        Initial learning rate; must be positive.
    repulsion_strength : float, default 1.0
        Weight of negative samples; must be nonnegative.
    negative_sample_rate : int, default 5
        Negative samples per positive sample.
    a, b : float or None, default None
        Curve parameters of the low-dimensional similarity. Give both or
        neither; when None they are derived from ``min_dist`` and ``spread``.
    metric_kwds : dict or None, default None
        Extra metric arguments. Only ``{"p": p}`` for ``"minkowski"`` (``p > 0``,
        default 2.0); any other key raises ``ValueError``.
    target_n_neighbors : int, default -1
        Neighbors used for the target graph in supervised fits; -1 uses
        ``n_neighbors``, otherwise at least 2.
    target_metric : {"categorical", "l2", "euclidean"}, default "categorical"
        Distance on ``y`` for supervised fits. With ``"categorical"``, the
        label -1 means unknown. Other values raise ``NotImplementedError``.
    target_weight : float, default 0.5
        Weight of the target in [0, 1]; 0 ignores the data, 1 ignores ``y``.
    densmap : bool, default False
        densMAP is not supported; True raises ``NotImplementedError``.
    output_metric : str, default "euclidean"
        Only ``"euclidean"`` (or ``"l2"``) is supported; any other value raises
        ``NotImplementedError``.
    neighbors : {'exact', 'ivf'}, default 'exact'
        Neighbor search of the graph. ``'exact'`` compares every pair of
        rows. ``'ivf'`` builds the graph from the approximate k-NN graph of
        :func:`mojolearn.knn_graph` with ``method='ivf'`` and its default
        lists and probes, seeded by `random_state`: much faster on large
        data, as Scanpy and cuML build their neighbor graphs. Inputs under
        12,288 rows use the exact search. Requires ``metric='euclidean'``.
        ``transform`` always searches exactly.
    numeric_mode : {'fast', 'identical'} or None, default None
        Numeric mode for this estimator; None uses the package default.

    Attributes
    ----------
    embedding_ : Array of shape (n_samples, n_components)
        The float32 embedding of the training data.
    n_features_in_ : int
        Number of features seen during ``fit``.
    input_copied_ : bool
        Whether ``X`` had to be copied to C-order float32.
    graph_ : tuple of (Array, Array, Array)
        The fuzzy simplicial set of the training rows (umap-learn's
        ``graph_``) in CSR form ``(indptr, indices, data)``: ``indptr`` is
        int64 of length ``n_samples + 1``, ``indices`` int32 and ``data``
        float32, one entry per stored edge, columns ascending within a row.
        The graph is symmetric. Pass it to graph clustering or diffusion as
        the weighted adjacency Scanpy calls ``connectivities``. Computed
        the first time it is read after ``fit`` (during ``fit`` when a
        ``graph`` was given), then kept until the next ``fit``. Not saved
        by ``save``.
    a_, b_ : float
        Curve parameters the layout optimizer used: `a` and `b` when given,
        otherwise the values derived from `min_dist` and `spread`.
    _n_neighbors : int
        The ``n_neighbors`` the fit used (umap-learn's name): ``n_neighbors``,
        or ``n_samples - 1`` (at least 2) when that is smaller; after a fit
        of one row, ``n_neighbors``.

    Notes
    -----
    ``transform`` keeps private copies of the training data and embedding,
    adding ``O(n_samples * (n_features + n_components))`` memory. It finds
    each new row's neighbors among the training rows, initializes it from
    their weighted embedding and refines it against the frozen training
    embedding for 100 epochs (``max(1, n_epochs // 3)`` when ``n_epochs`` is
    set) at ``learning_rate / 4``. The result for a row does not depend on
    the other rows in the call.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> X = np.random.default_rng(0).random((1000, 8), dtype=np.float32)
    >>> model = mojolearn.UMAP(n_neighbors=15, n_components=2).fit(X)
    >>> model.embedding_.shape
    (1000, 2)
    >>> Y = model.transform(X[:10])
    """

    _BINDING = "_mojolearn_umap"

    #: Every public operation is one native call: the constructor and
    #: set_params are the full-reset native constructor, which validates the
    #: parameters (bindings/umap_parameters_native_door.mojo); fit, fit_transform
    #: and transform run the whole lifecycle in the manifold owner
    #: (bindings/manifold_native_pack.mojo). The `_mode` class-creation wrappers
    #: leave this class unwrapped.
    _mojolearn_native_public = True

    # Takes `device=`: the metrics and x_decomp images of an operation come
    # from the estimator's binding route (bindings/mani_umap_native_door.mojo).
    _mojolearn_device = True

    # Runs as a native member of a meta-estimator: (member family, kind) of
    # core/member_families.mojo (MEMBER_FAMILY_MANIFOLD = 33) and core/manifold_member.mojo.
    _mojolearn_member = (33, 0)

    def __init__(self, n_neighbors=15, n_components=2, *, min_dist=0.1,
                 spread=1.0, n_epochs=None, random_state=0,
                 set_op_mix_ratio=1.0, local_connectivity=1.0,
                 metric="euclidean", init="spectral", learning_rate=1.0,
                 repulsion_strength=1.0, negative_sample_rate=5, a=None, b=None,
                 metric_kwds=None, target_n_neighbors=-1, target_metric="categorical",
                 target_weight=0.5, densmap=False, output_metric="euclidean", neighbors="exact",
                 numeric_mode=None, device=None):
        self.n_neighbors = n_neighbors
        self.n_components = n_components
        self.min_dist = min_dist
        self.spread = spread
        self.n_epochs = n_epochs
        self.random_state = random_state
        self.set_op_mix_ratio = set_op_mix_ratio
        self.local_connectivity = local_connectivity
        self.metric = metric
        self.init = init
        self.learning_rate = learning_rate
        self.repulsion_strength = repulsion_strength
        self.negative_sample_rate = negative_sample_rate
        self.a = a
        self.b = b
        self.metric_kwds = metric_kwds
        self.target_n_neighbors = target_n_neighbors
        self.target_metric = target_metric
        self.target_weight = target_weight
        self.densmap = densmap
        self.output_metric = output_metric
        self.neighbors = neighbors
        self.numeric_mode = numeric_mode
        self.device = device

    def fit(self, X, y=None, *, graph=None):
        """Fit the embedding to ``X``, or to a neighbor graph computed earlier.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features) or None
            Training data; converted to C-order float32 and must be finite.
            May be None when ``graph`` is given; then ``transform`` is not
            available and ``init="pca"`` is refused.
        y : array-like of shape (n_samples,) or (n_samples, n_targets), optional
            Target for supervised UMAP. Categorical labels (one per row, -1
            for unknown) or, with ``target_metric="l2"``, finite continuous
            values.
        graph : sparse matrix of shape (n_samples, n_samples) or None, default None
            A neighbor graph to start from instead of searching ``X``: a SciPy
            CSR matrix (or an ``(indptr, indices, data)`` tuple such as
            ``graph_``). With ``metric="precomputed"`` it holds the k-NN
            distances (row ``i`` stores the distance from row ``i`` to each of
            its neighbors, at least ``n_neighbors - 1`` per row, as scikit-learn's
            ``KNeighborsTransformer`` and Scanpy's ``obsp['distances']``); the
            ``n_neighbors - 1`` nearest of each row build the fuzzy graph, and
            ``X`` must be None. With any other metric it is the symmetric
            fuzzy graph itself (Scanpy's ``obsp['connectivities']``, or another
            model's ``graph_``), and the layout is optimized on it directly;
            ``y`` is then refused. ``metric`` and ``neighbors`` do not apply to
            a supplied graph.

        Returns
        -------
        self : UMAP
            The fitted estimator.

        Raises
        ------
        ValueError
            If ``X`` is not finite, has no rows, there are too few samples
            for spectral initialization (one row needs no initialization),
            or a parameter is out of range.

        Warns
        -----
        UserWarning
            If ``n_neighbors`` is not smaller than the number of rows: it is
            truncated (see ``n_neighbors``).
        NotImplementedError
            For ``densmap=True``, a non-euclidean ``output_metric`` or an
            unsupported ``target_metric``.
        """
        return _NATIVE(self, "family_mani_umap_fit", (X, y, graph), _NATIVE_CONTEXT)

    def fit_transform(self, X, y=None, *, graph=None):
        """Fit to ``X`` (or ``graph``) and return the training embedding.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features) or None
            Training data (see ``fit``).
        y : array-like, optional
            Target for supervised UMAP (see ``fit``).
        graph : sparse matrix of shape (n_samples, n_samples) or None, default None
            A neighbor graph to start from (see ``fit``).

        Returns
        -------
        embedding : Array of shape (n_samples, n_components)
            The float32 embedding, sharing memory with ``embedding_``.
        """
        return _NATIVE(self, "family_mani_umap_fit_transform", (X, y, graph), _NATIVE_CONTEXT)

    #: Output names `umap0`, `umap1`, ... (the class-prefixed form of scikit-learn's embeddings;
    #: bindings/feature_names_pack.mojo); with it the class has `set_output`.
    get_feature_names_out = names_rule(PREFIXED, "embedding_", 1)

    def transform(self, X):
        """Embed new rows in the fitted coordinate system without refitting.

        Each row is embedded independently: a batch of rows returns the same
        values as embedding the rows one at a time. Passing the exact training
        data returns a copy of the training embedding. Later edits of
        ``embedding_`` or of the original ``X`` do not change the model.

        Parameters
        ----------
        X : array-like of shape (n_queries, n_features)
            New rows; must be finite and have the training feature count.

        Returns
        -------
        embedding : Array of shape (n_queries, n_components)
            The float32 embedding of the new rows.

        Raises
        ------
        ValueError
            If the model is not fitted, the parameters or numeric mode changed
            since ``fit`` (refit first), the model was fitted on one row, the
            feature count differs, or ``X`` is not finite.
        """
        return _NATIVE(self, "family_mani_umap_transform", (X,), _NATIVE_CONTEXT)

    # `graph_` is built when it is read, not on every fit (lane
    # sc-leftovers-1, 2026-11-28): one native call over the fit's record and
    # retained training copy (bindings/mani_umap_native_door.mojo
    # `umap_graph_attribute`), kept until the next fit.
    @property
    def graph_(self):
        """The fitted fuzzy simplicial set as ``(indptr, indices, data)``
        (see the class Attributes)."""
        return _NATIVE(self, "family_mani_umap_graph", (), _NATIVE_CONTEXT)

    # Saved layout (lane/inference-forecast-umap-pca, 2026-09-15): training and
    # embedding (float32), `meta` <i8 [n_neighbors, n_components, n_epochs,
    # random_state, negative_sample_rate, n_epochs_is_none, input_copied],
    # `controls` <f4 [min_dist, spread, set_op_mix_ratio, local_connectivity,
    # learning_rate, repulsion_strength], `extras`, `metric`, `init`,
    # `numeric_mode`. On a CPU-only install a loaded model runs through the
    # metrics host binding.
    # Transform does not depend on the query batch. Until lane/umap-batch-fix
    # (2026-09-16) it did, four ways: the sigma floor was a mean over every
    # query's neighbor distances, each edge weight was scaled by the maximum
    # over the batch, the negative-sample draws were keyed by a row's position
    # in the batch, and with n_epochs unset the epoch count fell from 100 to 30
    # above ten thousand queries. All four read one row now (umap/transform.mojo;
    # measured closed on the CPU host route and on Metal), so a loaded model on
    # a CPU answers the GPU's bytes for a row whatever else is asked with it.
    def save(self, path):
        """Save the fitted model to ``path`` as an ``.npz`` file.

        The file holds the training rows, the embedding, the parameters and
        the numeric mode (not ``graph_``, ``a_`` or ``b_``). A model loaded with ``UMAP.load`` (or
        ``mojolearn.host_model``) can ``transform`` new rows, including on a
        CPU-only install, but cannot refit.

        Parameters
        ----------
        path : str or path-like
            Destination file.

        Raises
        ------
        ValueError
            If the model is not fitted.
        """
        return _ARCHIVE(self, "archive_save", (path,), _ARCHIVE_CONTEXT)

    @classmethod
    def load(cls, path, *, device=None):
        """Load a model written by ``save``.

        The loaded model transforms new rows against the saved training rows
        and embedding; it does not refit.

        Parameters
        ----------
        path : str or path-like
            File written by ``UMAP.save``.
        device : {None, 'gpu', 'cpu'}, default None
            Where the loaded model runs, as the constructor's `device`. None
            uses this installation's device, 'cpu' runs on the CPU and 'gpu'
            requires a GPU installation. Other values raise ValueError.

        Returns
        -------
        model : UMAP
            The restored model, with ``embedding_``, ``n_features_in_`` and
            ``input_copied_`` set.

        Raises
        ------
        ValueError
            If the file is not a UMAP model or its contents are inconsistent.
        """
        return _ARCHIVE(cls, "host_archive_load", (path, device), _ARCHIVE_CONTEXT)


def _config(i):
    return ("_transform_config", i)


_native_archive_bridge.register(UMAP, _UMAP_FORMAT, (
    # a model fitted from `graph=` without X holds no training rows (the format's `training`): its own reason
    ("need", "_transform_training", "ValueError", "UMAP save requires a successful fit",
     "_umap_supplied_graph_no_x", "UMAP save needs the training rows: this model was fitted from a graph "
     "without X; fit(X, graph=...) keeps X and can be saved"),
    ("format", "format", _UMAP_FORMAT),
    ("estimator", "estimator"),
    ("str", "numeric_mode", "_transform_mode"),
    ("str", "metric", "metric"),
    ("init_name", "init", "init", "array"),
    # option parity (lane/algos-decomp): metric code, minkowski p, a, b
    ("f8", "extras", (("float", _config(11)), ("float", _config(12)),
                      ("float", _config(13)), ("float", _config(14)))),
    ("array", "training", "_transform_training"),
    ("array", "embedding", "_transform_embedding"),
    ("i8", "meta", (("int", _config(0)), ("int", _config(1)), ("int", _config(2)),
                    ("int", _config(7)), ("int", _config(10)), ("noneflag", "n_epochs"),
                    ("bool_or", "input_copied_", False))),
    ("f4", "controls", (("float", _config(3)), ("float", _config(4)), ("float", _config(5)),
                        ("float", _config(6)), ("float", _config(8)), ("float", _config(9)))),
), native="umap", host_archive_umap_metrics=dict(_METRICS))  # core `native_archive_umap_members`

# The owner's fixed metric codes; random/PCA initialization uses the retained
# exact native decomp entries, with native mode selection.
_native_family_bridge.tables(family_mani_umap_metrics=dict(_METRICS))
