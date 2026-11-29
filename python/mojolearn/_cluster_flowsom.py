# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The self-organizing map and FlowSOM (bindings/flowsom_native_door.mojo).

Their public names are held by `_expansion_cluster.py`, which imports this
module; `_cluster_common.py` holds the base and the family owner.
"""
from ._cluster_common import _NATIVE, _NATIVE_CONTEXT, _XCluster, _enter_cluster_class


class SelfOrganizingMap(_XCluster):
    """Self-organizing map (Kohonen map) as trained by FlowSOM.

    Follows the FlowSOM R package's ``SOM`` and the Python ``flowsom`` package's ``SOMEstimator``: a grid
    of ``xdim * ydim`` codes is trained so that nearby codes on the grid describe nearby regions of the
    data. Each row is then mapped to its nearest code (`cluster_labels_`).

    The random draws come from `seed`; computation is float32 and the result is the same on every
    supported device.

    Parameters
    ----------
    xdim, ydim : int, default 10
        Width and height of the map grid; the map has ``xdim * ydim`` codes. Code ``u`` sits at grid
        position ``(u % xdim, u // xdim)``, as R FlowSOM's grid (the Python ``flowsom`` package puts it
        at ``(u // ydim, u % ydim)``; the two agree on the map distances when ``xdim == ydim``).
    rlen : int, default 10
        Number of passes over the data.
    mst : int, default 1
        Number of training runs. With ``mst > 1`` the learning-rate and radius ranges are split evenly
        over the runs, and after each run but the last the map distance between two codes becomes the
        number of edges between them in the minimum spanning tree of the codes.
    alpha : (float, float), default (0.05, 0.01)
        Start and end learning rate of online training. Batch training sets each code to its
        neighbourhood mean and does not use it.
    radius : (float, float) or None, default None
        Start and end neighbourhood radius, in grid steps (the map distance between two units is the
        larger of their column and row offsets). None uses the 0.67 quantile of all map distances
        down to 0.
    distf : int or str, default 2
        Distance between a row and a code: 1 or ``'manhattan'``, 2 or ``'euclidean'``, 3 or
        ``'chebyshev'``, 4 or ``'cosine'`` (one minus the cosine similarity).
    neighborhood : {'bubble', 'gaussian'}, default 'bubble'
        ``'bubble'`` updates every code within the radius by the same amount; ``'gaussian'`` weights
        each code by ``exp(-dist**2 / (2 * radius**2))`` of its map distance.
    training : {'batch', 'online'}, default 'batch'
        ``'online'`` is FlowSOM's training: ``rlen * n_samples`` steps, each drawing a row at random and
        moving the codes near its nearest code toward it, with the rate and the radius decreasing
        linearly. ``'batch'`` assigns every row to its nearest code in each pass and sets each code to
        the mean of the rows assigned to it and its map neighbours, with the radius decreasing over the
        passes; it runs every row in parallel. The default is ``'batch'`` (FlowSOM trains online).
    init : bool or {'sample', 'pca'}, default False
        Initial codes. False or ``'sample'`` takes ``xdim * ydim`` distinct rows of `X` at random;
        ``'pca'`` (or True with ``initf='pca'``) spreads the codes over the plane of the first two
        principal components, two standard deviations to each side of the mean.
    initf : {'pca'} or None, default None
        The initialization used when ``init=True``. Python functions are not called; FlowSOM's default
        ``Initialize_KWSP`` is not available, pass ``'pca'``, ``init=False`` or `codes`.
    codes : array-like of shape (xdim * ydim, n_features) or None, default None
        Explicit initial codes (with ``init=False``).
    importance : array-like of shape (n_features,) or None, default None
        Positive weight of each feature: the features are multiplied by their weights for training and
        mapping, and `codes_` is reported on the original scale.
    seed : int or None, default None
        Seed of the row draws (the initial rows, the online steps and the consensus samples). None is 0.
    random_state : int or None, default None
        Another name for `seed`; give one of them.
    numeric_mode : {'identical', 'fast'} or None, default None
        Numeric mode for this estimator. None uses the process default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device, 'cpu' runs on the CPU and 'gpu'
        requires a GPU installation.
    map : bool, default True
        Whether `fit` maps the rows to their nearest codes (`cluster_labels_`, `distances_`).

    Attributes
    ----------
    codes_ : Array of shape (xdim * ydim, n_features), float32
        The trained codes.
    cluster_labels_ : Array of shape (n_samples,), int32, or None
        Index of each training row's nearest code (None with ``map=False``).
    labels_ : Array of shape (n_samples,), int32, or None
        The same as `cluster_labels_`.
    distances_ : Array of shape (n_samples,), float32, or None
        Distance of each training row to its code, by `distf`.
    radius_ : float
        Start radius used.
    n_features_in_ : int
        Number of features seen in `fit`.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> X = np.random.default_rng(0).normal(size=(500, 4)).astype(np.float32)
    >>> som = mojolearn.SelfOrganizingMap(xdim=5, ydim=5, seed=1).fit(X)
    >>> som.codes_.shape
    (25, 4)
    """
    _mojolearn_device = True

    def __init__(self, xdim=10, ydim=10, rlen=10, mst=1, alpha=(0.05, 0.01), *, radius=None, distf=2,
                 neighborhood="bubble", training="batch", init=False, initf=None, map=True, codes=None,
                 importance=None, seed=None, random_state=None, numeric_mode=None, device=None):
        self.xdim = xdim
        self.ydim = ydim
        self.rlen = rlen
        self.mst = mst
        self.alpha = alpha
        self.radius = radius
        self.distf = distf
        self.neighborhood = neighborhood
        self.training = training
        self.init = init
        self.initf = initf
        self.map = map
        self.codes = codes
        self.importance = importance
        self.seed = seed
        self.random_state = random_state
        self.numeric_mode = numeric_mode
        self.device = device

    def fit(self, X, y=None):
        """Train the map on `X`.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training rows, converted to float32. NaN or infinity raises ValueError.
        y : None
            Ignored.

        Returns
        -------
        self : SelfOrganizingMap
            The fitted estimator.
        """
        return _NATIVE(self, "family_cfa_som_fit", (None, X, y), _NATIVE_CONTEXT)

    def predict(self, X):
        """Map each row of `X` to its nearest code.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Rows to map, with the number of features seen in `fit`.

        Returns
        -------
        labels : ndarray of shape (n_samples,), int32
            Index of each row's nearest code (the lowest index on a tie).
        """
        return _NATIVE(self, "family_xc_som_predict", (None, X), _NATIVE_CONTEXT)

    def fit_predict(self, X, y=None):
        """Train the map on `X` and return each row's nearest code.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training rows, converted to float32.
        y : None
            Ignored.

        Returns
        -------
        labels : Array of shape (n_samples,), int32
            `cluster_labels_`.
        """
        return _NATIVE(self, "family_cfa_som_fit_predict", (None, X, y), _NATIVE_CONTEXT)


class FlowSOM(_XCluster):
    """FlowSOM clustering of cytometry data: a self-organizing map, then consensus metaclustering.

    Follows Van Gassen et al. (2015), the FlowSOM R package and the Python ``flowsom`` package's
    ``FlowSOMEstimator``: the rows are mapped to the codes of a self-organizing map (see
    `SelfOrganizingMap`), the minimum spanning tree of the codes is built for display, and the codes are
    grouped into `n_clusters` metaclusters by consensus hierarchical clustering (ConsensusClusterPlus): `H`
    repetitions each cluster a random fraction of the codes into `K` clusters, the share of repetitions
    that put two codes together is their consensus, and the codes are clustered on one minus the
    consensus. Each row's metacluster is its code's (`metacluster_labels_`, also `labels_`).

    The repetitions run in parallel, each with its own draws from `seed`. The final clustering uses the
    consensus as a distance, as R FlowSOM's ConsensusClusterPlus does; the Python ``flowsom`` package's
    ``fit_predict`` instead clusters the codes themselves with average linkage (its consensus matrix is
    not used there), so its metaclusters can differ. Computation is float32 and the result is the same
    on every supported device.

    Parameters
    ----------
    n_clusters : int, default 10
        Number of metaclusters.
    xdim, ydim : int, default 10
        Width and height of the map grid; the map has ``xdim * ydim`` codes. Code ``u`` sits at grid
        position ``(u % xdim, u // xdim)``, as R FlowSOM's grid (the Python ``flowsom`` package puts it
        at ``(u // ydim, u % ydim)``; the two agree on the map distances when ``xdim == ydim``).
    rlen : int, default 10
        Number of passes over the data.
    mst : int, default 1
        Number of training runs. With ``mst > 1`` the learning-rate and radius ranges are split evenly
        over the runs, and after each run but the last the map distance between two codes becomes the
        number of edges between them in the minimum spanning tree of the codes.
    alpha : (float, float), default (0.05, 0.01)
        Start and end learning rate of online training. Batch training sets each code to its
        neighbourhood mean and does not use it.
    radius : (float, float) or None, default None
        Start and end neighbourhood radius, in grid steps (the map distance between two units is the
        larger of their column and row offsets). None uses the 0.67 quantile of all map distances
        down to 0.
    distf : int or str, default 2
        Distance between a row and a code: 1 or ``'manhattan'``, 2 or ``'euclidean'``, 3 or
        ``'chebyshev'``, 4 or ``'cosine'`` (one minus the cosine similarity).
    neighborhood : {'bubble', 'gaussian'}, default 'bubble'
        ``'bubble'`` updates every code within the radius by the same amount; ``'gaussian'`` weights
        each code by ``exp(-dist**2 / (2 * radius**2))`` of its map distance.
    training : {'batch', 'online'}, default 'batch'
        ``'online'`` is FlowSOM's training: ``rlen * n_samples`` steps, each drawing a row at random and
        moving the codes near its nearest code toward it, with the rate and the radius decreasing
        linearly. ``'batch'`` assigns every row to its nearest code in each pass and sets each code to
        the mean of the rows assigned to it and its map neighbours, with the radius decreasing over the
        passes; it runs every row in parallel. The default is ``'batch'`` (FlowSOM trains online).
    init : bool or {'sample', 'pca'}, default False
        Initial codes. False or ``'sample'`` takes ``xdim * ydim`` distinct rows of `X` at random;
        ``'pca'`` (or True with ``initf='pca'``) spreads the codes over the plane of the first two
        principal components, two standard deviations to each side of the mean.
    initf : {'pca'} or None, default None
        The initialization used when ``init=True``. Python functions are not called; FlowSOM's default
        ``Initialize_KWSP`` is not available, pass ``'pca'``, ``init=False`` or `codes`.
    codes : array-like of shape (xdim * ydim, n_features) or None, default None
        Explicit initial codes (with ``init=False``).
    importance : array-like of shape (n_features,) or None, default None
        Positive weight of each feature: the features are multiplied by their weights for training and
        mapping, and `codes_` is reported on the original scale.
    seed : int or None, default None
        Seed of the row draws (the initial rows, the online steps and the consensus samples). None is 0.
    random_state : int or None, default None
        Another name for `seed`; give one of them.
    numeric_mode : {'identical', 'fast'} or None, default None
        Numeric mode for this estimator. None uses the process default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device, 'cpu' runs on the CPU and 'gpu'
        requires a GPU installation.
    K : int or None, default None
        Number of clusters of each repetition. None uses `n_clusters`.
    H : int, default 100
        Number of repetitions (ConsensusClusterPlus' ``reps``).
    resample_proportion : float, default 0.9
        Fraction of the codes each repetition clusters (``pItem``); it draws
        ``int(xdim * ydim * resample_proportion)`` codes.
    linkage : {'average', 'complete', 'single', 'ward'}, default 'average'
        Linkage of the repetitions' and the final hierarchical clusterings.

    Attributes
    ----------
    codes_ : Array of shape (xdim * ydim, n_features), float32
        The trained codes.
    cluster_labels_ : Array of shape (n_samples,), int32
        Index of each training row's code.
    distances_ : Array of shape (n_samples,), float32
        Distance of each training row to its code, by `distf`.
    metaclustering_ : Array of shape (xdim * ydim,), int32
        Metacluster of each code.
    metacluster_labels_ : Array of shape (n_samples,), int32
        Metacluster of each training row.
    labels_ : Array of shape (n_samples,), int32
        The same as `metacluster_labels_`.
    consensus_matrix_ : Array of shape (xdim * ydim, xdim * ydim), float32
        Share of the repetitions drawing both codes that clustered them together (1 on the diagonal).
    mst_edges_ : Array of shape (xdim * ydim - 1, 2), int32
        Edges of the minimum spanning tree of the codes (euclidean), each as (parent, code), in the order
        the tree grew from code 0.
    mst_lengths_ : Array of shape (xdim * ydim - 1,), float32
        Euclidean length of each edge.
    radius_ : float
        Start radius used.
    n_clusters_ : int
        Number of metaclusters.
    n_features_in_ : int
        Number of features seen in `fit`.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> X = np.vstack([rng.normal(c, 0.3, size=(200, 3)) for c in (0, 3, 6)]).astype(np.float32)
    >>> labels = mojolearn.FlowSOM(n_clusters=3, xdim=4, ydim=4, seed=1).fit_predict(X)
    """
    _mojolearn_device = True

    def __init__(self, n_clusters=10, *, xdim=10, ydim=10, rlen=10, mst=1, alpha=(0.05, 0.01), radius=None,
                 distf=2, neighborhood="bubble", training="batch", init=False, initf=None, codes=None,
                 importance=None, K=None, H=100, resample_proportion=0.9, linkage="average", seed=None,
                 random_state=None, numeric_mode=None, device=None):
        self.n_clusters = n_clusters
        self.xdim = xdim
        self.ydim = ydim
        self.rlen = rlen
        self.mst = mst
        self.alpha = alpha
        self.radius = radius
        self.distf = distf
        self.neighborhood = neighborhood
        self.training = training
        self.init = init
        self.initf = initf
        self.codes = codes
        self.importance = importance
        self.K = K
        self.H = H
        self.resample_proportion = resample_proportion
        self.linkage = linkage
        self.seed = seed
        self.random_state = random_state
        self.numeric_mode = numeric_mode
        self.device = device

    def fit(self, X, y=None):
        """Train the map on `X`, then metacluster its codes.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training rows (such as arcsinh-transformed marker intensities), converted to float32. NaN
            or infinity raises ValueError.
        y : None
            Ignored.

        Returns
        -------
        self : FlowSOM
            The fitted estimator.
        """
        return _NATIVE(self, "family_cfa_flowsom_fit", (None, X, y), _NATIVE_CONTEXT)

    def predict(self, X):
        """The metacluster of each row of `X`, through its nearest code.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Rows to label, with the number of features seen in `fit`.

        Returns
        -------
        labels : ndarray of shape (n_samples,), int32
            Metacluster of each row.
        """
        return _NATIVE(self, "family_xc_flowsom_predict", (None, X), _NATIVE_CONTEXT)

    def fit_predict(self, X, y=None):
        """Fit on `X` and return the metacluster of each row.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training rows, converted to float32.
        y : None
            Ignored.

        Returns
        -------
        labels : Array of shape (n_samples,), int32
            `metacluster_labels_`.
        """
        return _NATIVE(self, "family_cfa_flowsom_fit_predict", (None, X, y), _NATIVE_CONTEXT)


# glue: once at import. The cluster door holds these classes' public names and the family's fixed tables;
# imported first, this module imports it, and it imports every cluster algorithm module (this one included).
# Fixed fields replaced by the native fit owners, for callback-free release.
_enter_cluster_class(SelfOrganizingMap, ('cluster_labels_', 'codes_', 'distances_', 'labels_', 'n_features_in_',
                                         'radius_'))
_enter_cluster_class(FlowSOM, ('cluster_labels_', 'codes_', 'consensus_matrix_', 'distances_', 'labels_',
                               'metacluster_labels_', 'metaclustering_', 'mst_edges_', 'mst_lengths_',
                               'n_clusters_', 'n_features_in_', 'radius_'))
from . import _expansion_cluster  # noqa: E402,F401
