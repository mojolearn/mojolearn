# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Isomap, ClassicalMDS, MDS, LocallyLinearEmbedding and the import-time connection of their native
owner (bindings/mani_decomp_native_door.mojo).

Moved whole out of `_expansion_decomp.py` (lane py-algo-b3, 2026-11-28); `_expansion_decomp`,
`mojolearn.manifold` and `mojolearn.<name>` still name these classes.
"""
from . import _native_family_bridge, _native_runtime_manifold_bridge
from ._decomp_common import _Base
from ._feature_names import names_rule, PREFIXED

__all__ = ["Isomap", "MDS", "ClassicalMDS", "LocallyLinearEmbedding"]


# ================================================================ manifold: Isomap, MDS, LLE
_PD_KIND = {"manhattan": 1, "cityblock": 1, "l1": 1, "chebyshev": 2, "infinity": 2, "cosine": 4}


# The manifold estimators' metric rule (`_metric_spec`), distances, kNN
# matrices, kernel centering and top eigenpairs run in their compiled owner
# (bindings/mani_decomp_native_door.mojo); `_PD_KIND` is its table.


# TOMBSTONE: _lanczos_batch, _lanczos_top (dead Python Lanczos driver: the top-eigenpair route runs in bindings/mani_decomp_native_door.mojo and x_decomp/kpca_owner.mojo) deleted 2026-11-08 by bddde2ea2e; code recoverable at 41ffcec665.
# Restore: git apply experiments/removed/dead_python_loops.patch


# Reference: scikit-learn `manifold/_isomap.py` with
# `KernelPCA(kernel='precomputed')` and `utils/graph.py`: the kNN distance
# graph (ties to the lower index), all-pairs shortest paths by Dijkstra
# (one source per thread), the kernel -0.5 * D^2 centered, its top
# eigenpairs (Jacobi eigh). path_method 'FW' runs the same Dijkstra
# (x_decomp/NOT_IMPLEMENTED.tsv: deliberately divergent). Metrics per
# DEVIATION 5319. A callable or any other metric is refused by name.
class Isomap(_Base):
    """Isomap embedding: kernel PCA on geodesic distances.

    Follows scikit-learn's ``Isomap``: builds a nearest-neighbor (or radius)
    graph, computes shortest-path distances on it, and embeds the centered
    kernel ``-0.5 * D**2`` by its top eigenvectors. If the graph has more
    than one connected component, a warning is issued and the components are
    joined. Shortest paths always use Dijkstra's algorithm, and the
    eigenproblem is always solved exactly.

    Parameters
    ----------
    n_neighbors : int or None, default 5
        Neighbors per point. Set to None to use ``radius`` instead.
    radius : float or None, default None
        Connect every point within this distance (inclusive). Only one of
        ``n_neighbors`` and ``radius`` may be set.
    n_components : int, default 2
        Embedding dimension.
    eigen_solver : {"auto", "dense"}, default "auto"
        Both solve exactly. ``"arpack"`` raises NotImplementedError.
    tol : ignored
    max_iter : ignored
    path_method : {"auto", "FW", "D"}, default "auto"
        Accepted for scikit-learn compatibility; every value runs Dijkstra.
    neighbors_algorithm : ignored
    n_jobs : ignored
    metric : str, default "minkowski"
        Distance metric: ``"euclidean"``, ``"l2"``, ``"minkowski"`` (with ``p``), ``"manhattan"``
        (``"cityblock"``, ``"l1"``), ``"chebyshev"`` (``"infinity"``) or
        ``"cosine"``; a callable or any other name raises
        NotImplementedError.
    p : float, default 2
        Minkowski power (must be positive).
    metric_params : dict or None, default None
        Only ``{"p": ...}`` is supported; other keys raise
        NotImplementedError.
    numeric_mode : {"identical", "fast"} or None, default None
        Numeric mode for this estimator. None uses the package default
        (``"identical"`` unless changed). In ``identical`` mode, Mojolearn returns
        the same bits on Apple, NVIDIA and AMD GPUs.

    Attributes
    ----------
    embedding_ : ndarray of shape (n_samples, n_components)
    dist_matrix_ : ndarray of shape (n_samples, n_samples)
        Geodesic distances between training points.
    n_connected_components_ : int
    n_features_in_ : int

    Raises
    ------
    ValueError
        If both or neither of ``n_neighbors`` and ``radius`` are set,
        ``radius`` is negative, or ``path_method`` or ``eigen_solver`` is
        unknown.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> X = np.random.default_rng(0).random((500, 8), dtype=np.float32)
    >>> Y = mojolearn.Isomap(n_neighbors=10, n_components=2).fit_transform(X)
    """
    _parameters = ("n_neighbors", "radius", "n_components", "eigen_solver", "path_method", "metric", "p", "numeric_mode",
                   "max_iter", "metric_params", "n_jobs", "neighbors_algorithm", "tol", "device")

    # Takes `device=`: every image of an operation comes from the estimator's
    # binding route (providers/python/member_xdecomp_boundary_door.mojo `_mani_binding`).
    _mojolearn_device = True
    _mojolearn_member = (32, 16)

    def __init__(self, *, n_neighbors=5, radius=None, n_components=2, eigen_solver="auto", tol=0, max_iter=None,
                 path_method="auto", neighbors_algorithm="auto", n_jobs=None, metric="minkowski", p=2,
                 metric_params=None, numeric_mode=None, device=None):
        self.n_neighbors, self.radius, self.n_components = n_neighbors, radius, n_components
        self.eigen_solver, self.tol, self.max_iter, self.path_method = eigen_solver, tol, max_iter, path_method
        self.neighbors_algorithm, self.n_jobs, self.metric, self.p = neighbors_algorithm, n_jobs, metric, p
        self.metric_params, self.numeric_mode, self.device = metric_params, numeric_mode, device

    def vendor_used(self):
        """The backend this estimator runs on.

        Returns
        -------
        str
            ``'metal'``, ``'cuda'``, ``'hip'`` or ``'cpu'``, read from the
            compiled binary the estimator uses.
        """
        return _NATIVE(self, "family_mani_vendor_used", (), _NATIVE_CONTEXT)

    def numeric_mode_used(self):
        """The numeric mode this estimator runs in.

        Returns
        -------
        str
            ``'identical'`` or ``'fast'``, read from the compiled binary the
            estimator uses, not from the argument it was given.
        """
        return _NATIVE(self, "family_mani_numeric_mode_used", (), _NATIVE_CONTEXT)

    @_native_runtime_manifold_bridge.native_lifecycle
    def fit(self, X, y=None):
        """Compute the embedding of X.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        y : ignored

        Returns
        -------
        self
        """
        return _NATIVE(self, "family_mani_iso_fit",
                       (None, None, X, y), _NATIVE_CONTEXT)

    @_native_runtime_manifold_bridge.native_lifecycle
    def fit_transform(self, X, y=None):
        """Fit the model and return ``embedding_``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        y : ignored

        Returns
        -------
        ndarray of shape (n_samples, n_components), float32
        """
        return _NATIVE(self, "family_mani_iso_fit_transform",
                       (None, None, X, y), _NATIVE_CONTEXT)

    #: Output names `isomap0`, ..., scikit-learn's (bindings/feature_names_pack.mojo); with it the class has
    #: `set_output`.
    get_feature_names_out = names_rule(PREFIXED, "embedding_", 1)

    @_native_runtime_manifold_bridge.native_lifecycle
    def transform(self, X):
        """Embed new points.

        Each query's geodesic distance to the training points goes through
        its nearest training neighbors (or, with ``radius``, every training
        point within the radius), then is projected as in kernel PCA.

        Parameters
        ----------
        X : array-like of shape (n_queries, n_features)

        Returns
        -------
        ndarray of shape (n_queries, n_components), float32

        Raises
        ------
        ValueError
            With ``radius``, if a query has no training point within it.
        """
        return _NATIVE(self, "family_mani_iso_transform",
                       (None, None, X), _NATIVE_CONTEXT)

    def reconstruction_error(self):
        """Return the reconstruction error of the embedding.

        Computed as in scikit-learn: the Frobenius norm of the difference
        between the centered geodesic kernel and its rank-``n_components``
        approximation, divided by ``n_samples``.

        Returns
        -------
        float
        """
        return _NATIVE(self, "family_mani_iso_reconstruction_error",
                       (None, None), _NATIVE_CONTEXT)
# Reference: scikit-learn `manifold/_classical_mds.py`.
class ClassicalMDS(_Base):
    """Classical (Torgerson) multidimensional scaling.

    Follows scikit-learn's ``ClassicalMDS``: double-centers ``-0.5 * D**2``
    for the pairwise distances D and embeds by its top eigenvectors scaled
    by the square roots of the eigenvalues.

    Parameters
    ----------
    n_components : int, default 2
        Embedding dimension.
    metric : str, default "euclidean"
        ``"precomputed"`` (X is a distance matrix) or a distance metric:
        ``"euclidean"``, ``"l2"``, ``"minkowski"`` (``p`` from ``metric_params``), ``"manhattan"``
        (``"cityblock"``, ``"l1"``), ``"chebyshev"`` (``"infinity"``) or
        ``"cosine"``; a callable or any other name raises
        NotImplementedError.
    metric_params : dict or None, default None
        Only ``{"p": ...}`` is supported.
    numeric_mode : {"identical", "fast"} or None, default None
        Numeric mode for this estimator. None uses the package default
        (``"identical"`` unless changed). In ``identical`` mode, Mojolearn returns
        the same bits on Apple, NVIDIA and AMD GPUs.

    Attributes
    ----------
    embedding_ : ndarray of shape (n_samples, n_components)
    eigenvalues_ : ndarray of shape (n_components,)
    dissimilarity_matrix_ : ndarray of shape (n_samples, n_samples)
    n_features_in_ : int

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> X = np.random.default_rng(0).random((500, 8), dtype=np.float32)
    >>> Y = mojolearn.ClassicalMDS(n_components=2).fit_transform(X)
    """
    _parameters = ("n_components", "metric", "numeric_mode",
                   "metric_params", "device")

    # Takes `device=`: every image of an operation comes from the estimator's
    # binding route (providers/python/member_xdecomp_boundary_door.mojo `_mani_binding`).
    _mojolearn_device = True

    def __init__(self, n_components=2, *, metric="euclidean", metric_params=None, numeric_mode=None, device=None):
        self.n_components, self.metric, self.metric_params, self.numeric_mode = n_components, metric, metric_params, numeric_mode
        self.device = device

    def vendor_used(self):
        """The backend this estimator runs on.

        Returns
        -------
        str
            ``'metal'``, ``'cuda'``, ``'hip'`` or ``'cpu'``, read from the
            compiled binary the estimator uses.
        """
        return _NATIVE(self, "family_mani_vendor_used", (), _NATIVE_CONTEXT)

    def numeric_mode_used(self):
        """The numeric mode this estimator runs in.

        Returns
        -------
        str
            ``'identical'`` or ``'fast'``, read from the compiled binary the
            estimator uses, not from the argument it was given.
        """
        return _NATIVE(self, "family_mani_numeric_mode_used", (), _NATIVE_CONTEXT)

    @_native_runtime_manifold_bridge.native_lifecycle
    def fit(self, X, y=None):
        """Compute the embedding.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features) or (n_samples, n_samples)
            Data, or a distance matrix with ``metric="precomputed"``.
        y : ignored

        Returns
        -------
        self
        """
        return _NATIVE(self, "family_mani_cmds_fit",
                       (None, None, X, y), _NATIVE_CONTEXT)

    @_native_runtime_manifold_bridge.native_lifecycle
    def fit_transform(self, X, y=None):
        """Compute the embedding and return ``embedding_``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features) or (n_samples, n_samples)
        y : ignored

        Returns
        -------
        ndarray of shape (n_samples, n_components), float32
        """
        return _NATIVE(self, "family_mani_cmds_fit_transform",
                       (None, None, X, y), _NATIVE_CONTEXT)
# Reference: scikit-learn `manifold/_mds.py`, `_smacof_single`, `smacof`.
# Random starts come from the Philox stream. init='random' is the default
# sklearn's FutureWarning names. Non-metric: the disparities are the
# isotonic regression of the distances on the dissimilarities (the linear
# lane's IsotonicRegression), rescaled.
class MDS(_Base):
    """Multidimensional scaling by SMACOF.

    Follows scikit-learn's ``MDS``: minimizes stress with the Guttman
    transform from ``n_init`` starts and keeps the start with the lowest
    stress. ``metric_mds=False`` runs Kruskal's non-metric SMACOF. Random
    starts come from mojolearn's own generator.

    Parameters
    ----------
    n_components : int, default 2
        Embedding dimension.
    metric_mds : bool, default True
        Metric (True) or non-metric (False) MDS.
    n_init : int, default 1
        Number of random starts (with ``init="random"``).
    init : {"random", "classical_mds"} or array-like, default "random"
        Starting configuration: random, the :class:`ClassicalMDS`
        embedding, or an array of shape (n_samples, n_components).
    max_iter : int, default 300
        Maximum SMACOF iterations per start.
    verbose : ignored
    eps : float, default 1e-6
        Convergence tolerance on the stress.
    n_jobs : ignored
    random_state : int or None, default None
        Seed for random starts; None means 0.
    metric : str, default "euclidean"
        ``"precomputed"`` (X is a dissimilarity matrix) or a distance
        metric: ``"euclidean"``, ``"l2"``, ``"minkowski"`` (``p`` from ``metric_params``), ``"manhattan"``
        (``"cityblock"``, ``"l1"``), ``"chebyshev"`` (``"infinity"``) or
        ``"cosine"``; a callable or any other name raises
        NotImplementedError.
    metric_params : dict or None, default None
        Only ``{"p": ...}`` is supported.
    normalized_stress : bool or "auto", default "auto"
        Report normalized stress (Kruskal's stress-1). ``"auto"`` is True
        for non-metric MDS and False otherwise.
    numeric_mode : {"identical", "fast"} or None, default None
        Numeric mode for this estimator. None uses the package default
        (``"identical"`` unless changed). In ``identical`` mode, Mojolearn returns
        the same bits on Apple, NVIDIA and AMD GPUs.

    Attributes
    ----------
    embedding_ : ndarray of shape (n_samples, n_components)
    stress_ : float
    n_iter_ : int
    dissimilarity_matrix_ : ndarray of shape (n_samples, n_samples)
    n_features_in_ : int

    Raises
    ------
    ValueError
        For an unknown ``init``, or with ``metric_mds=False`` when
        ``n_samples**2`` exceeds ``2**31 - 1``.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> X = np.random.default_rng(0).random((300, 8), dtype=np.float32)
    >>> Y = mojolearn.MDS(n_components=2, random_state=0).fit_transform(X)
    """
    _parameters = ("n_components", "metric_mds", "n_init", "init", "max_iter", "eps", "random_state", "metric",
                   "normalized_stress", "numeric_mode",
                   "metric_params", "n_jobs", "verbose", "device")

    # Takes `device=`: every image of an operation comes from the estimator's
    # binding route (providers/python/member_xdecomp_boundary_door.mojo `_mani_binding`).
    _mojolearn_device = True
    # A native member that fits and exports its embedding (core/xdecomp_member.mojo kind 18, lane mf-member8).
    # No transform, no coef_ or feature_importances_.
    _mojolearn_member = (32, 18)

    def __init__(self, n_components=2, *, metric_mds=True, n_init=1, init="random", max_iter=300, verbose=0,
                 eps=1e-6, n_jobs=None, random_state=None, metric="euclidean", metric_params=None,
                 normalized_stress="auto", numeric_mode=None, device=None):
        self.n_components, self.metric_mds, self.n_init, self.init = n_components, metric_mds, n_init, init
        self.max_iter, self.verbose, self.eps, self.n_jobs = max_iter, verbose, eps, n_jobs
        self.random_state, self.metric, self.metric_params = random_state, metric, metric_params
        self.normalized_stress, self.numeric_mode, self.device = normalized_stress, numeric_mode, device

    @_native_runtime_manifold_bridge.native_lifecycle
    def fit_transform(self, X, y=None, init=None):
        """Compute the embedding and return it.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features) or (n_samples, n_samples)
            Data, or dissimilarities with ``metric="precomputed"``.
        y : ignored
        init : array-like of shape (n_samples, n_components) or None, default None
            Starting configuration; overrides the ``init`` parameter.

        Returns
        -------
        ndarray of shape (n_samples, n_components), float32
        """
        return _NATIVE(self, "family_mani_mds_fit_transform",
                       (None, None, X, init, y), _NATIVE_CONTEXT)

    def vendor_used(self):
        """The backend this estimator runs on.

        Returns
        -------
        str
            ``'metal'``, ``'cuda'``, ``'hip'`` or ``'cpu'``, read from the
            compiled binary the estimator uses.
        """
        return _NATIVE(self, "family_mani_vendor_used", (), _NATIVE_CONTEXT)

    def numeric_mode_used(self):
        """The numeric mode this estimator runs in.

        Returns
        -------
        str
            ``'identical'`` or ``'fast'``, read from the compiled binary the
            estimator uses, not from the argument it was given.
        """
        return _NATIVE(self, "family_mani_numeric_mode_used", (), _NATIVE_CONTEXT)

    @_native_runtime_manifold_bridge.native_lifecycle
    def fit(self, X, y=None, init=None):
        """Compute the embedding.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features) or (n_samples, n_samples)
        y : ignored
        init : array-like of shape (n_samples, n_components) or None, default None
            Starting configuration; overrides the ``init`` parameter.

        Returns
        -------
        self
        """
        return _NATIVE(self, "family_mani_mds_fit",
                       (None, None, X, init, y), _NATIVE_CONTEXT)
# LocallyLinearEmbedding's shift-invert route (`_lle_smallest`) and its
# policy run in the compiled owner (bindings/mani_decomp_native_door.mojo).


# Reference: scikit-learn `manifold/_locally_linear.py`:
# `barycenter_kneighbors_graph`, `barycenter_weights`, `null_space` (here
# the smallest right singular vectors of I - W, which are M's smallest
# eigenvectors), `locally_linear_embedding`, `transform`. M = (I - W)^T
# (I - W), its n_components + 1 smallest eigenvectors, the first dropped.
# method='ltsa', 'hessian' and 'modified' build sklearn's M as a stacked
# factor (M = B^T B) and take the same SVD route. eigen_solver='auto' with
# method='standard' past 200 rows (sklearn's ARPACK policy) takes
# `_lle_smallest`, shift-invert subspace iteration on the deflated factor;
# 'dense' (and every other case) the full one-sided Jacobi SVD.
class LocallyLinearEmbedding(_Base):
    """Locally linear embedding.

    Follows scikit-learn's ``LocallyLinearEmbedding``: reconstructs each
    point from its Euclidean nearest neighbors and finds the low-dimensional
    embedding that best preserves those reconstruction weights. Supports the
    standard, LTSA, Hessian and modified variants.

    Parameters
    ----------
    n_neighbors : int, default 5
        Neighbors per point; must be less than ``n_samples``.
    n_components : int, default 2
        Embedding dimension.
    reg : float, default 1e-3
        Regularization of the local weight solves.
    eigen_solver : {"auto", "dense"}, default "auto"
        ``"dense"`` always runs the full exact solve. ``"auto"`` with
        ``method="standard"``, more than 200 samples and ``n_components + 1 <
        10`` uses an iterative solver for the smallest eigenvectors;
        otherwise it runs the full solve. ``"arpack"`` raises
        NotImplementedError.
    tol : ignored
    max_iter : int, default 100
        Iteration limit of the iterative solver.
    method : {"standard", "ltsa", "hessian", "modified"}, default "standard"
        LLE variant. ``"hessian"`` needs ``n_neighbors > n_components *
        (n_components + 3) / 2``; ``"modified"`` needs ``n_neighbors >=
        n_components``.
    hessian_tol : float, default 1e-4
        Tolerance for ``method="hessian"``.
    modified_tol : float, default 1e-12
        Tolerance for ``method="modified"``.
    neighbors_algorithm : ignored
    random_state : int or None, default None
        Seed of the iterative solver's start; None means 0.
    n_jobs : ignored
    numeric_mode : {"identical", "fast"} or None, default None
        Numeric mode for this estimator. None uses the package default
        (``"identical"`` unless changed). In ``identical`` mode, Mojolearn returns
        the same bits on Apple, NVIDIA and AMD GPUs.

    Attributes
    ----------
    embedding_ : ndarray of shape (n_samples, n_components)
    reconstruction_error_ : float
    n_features_in_ : int

    Raises
    ------
    ValueError
        For an unknown ``method`` or ``eigen_solver``, or ``n_neighbors``
        out of range for the method.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> X = np.random.default_rng(0).random((500, 8), dtype=np.float32)
    >>> Y = mojolearn.LocallyLinearEmbedding(n_neighbors=10, n_components=2).fit_transform(X)
    """
    _parameters = ("n_neighbors", "n_components", "reg", "eigen_solver", "method", "random_state", "numeric_mode",
                   "hessian_tol", "max_iter", "modified_tol", "n_jobs", "neighbors_algorithm", "tol", "device")

    # Takes `device=`: every image of an operation comes from the estimator's
    # binding route (providers/python/member_xdecomp_boundary_door.mojo `_mani_binding`).
    _mojolearn_device = True
    _mojolearn_member = (32, 17)

    def __init__(self, *, n_neighbors=5, n_components=2, reg=1e-3, eigen_solver="auto", tol=1e-6, max_iter=100,
                 method="standard", hessian_tol=1e-4, modified_tol=1e-12, neighbors_algorithm="auto",
                 random_state=None, n_jobs=None, numeric_mode=None, device=None):
        self.n_neighbors, self.n_components, self.reg, self.eigen_solver = n_neighbors, n_components, reg, eigen_solver
        self.tol, self.max_iter, self.method, self.hessian_tol = tol, max_iter, method, hessian_tol
        self.modified_tol, self.neighbors_algorithm, self.random_state = modified_tol, neighbors_algorithm, random_state
        self.n_jobs, self.numeric_mode, self.device = n_jobs, numeric_mode, device

    def vendor_used(self):
        """The backend this estimator runs on.

        Returns
        -------
        str
            ``'metal'``, ``'cuda'``, ``'hip'`` or ``'cpu'``, read from the
            compiled binary the estimator uses.
        """
        return _NATIVE(self, "family_mani_vendor_used", (), _NATIVE_CONTEXT)

    def numeric_mode_used(self):
        """The numeric mode this estimator runs in.

        Returns
        -------
        str
            ``'identical'`` or ``'fast'``, read from the compiled binary the
            estimator uses, not from the argument it was given.
        """
        return _NATIVE(self, "family_mani_numeric_mode_used", (), _NATIVE_CONTEXT)

    @_native_runtime_manifold_bridge.native_lifecycle
    def fit(self, X, y=None):
        """Compute the embedding of X.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        y : ignored

        Returns
        -------
        self
        """
        return _NATIVE(self, "family_mani_lle_fit",
                       (None, None, X, y), _NATIVE_CONTEXT)

    @_native_runtime_manifold_bridge.native_lifecycle
    def fit_transform(self, X, y=None):
        """Compute the embedding and return ``embedding_``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        y : ignored

        Returns
        -------
        ndarray of shape (n_samples, n_components), float32
        """
        return _NATIVE(self, "family_mani_lle_fit_transform",
                       (None, None, X, y), _NATIVE_CONTEXT)

    #: Output names `locallylinearembedding0`, ..., scikit-learn's (bindings/feature_names_pack.mojo); with it
    #: the class has `set_output`.
    get_feature_names_out = names_rule(PREFIXED, "embedding_", 1)

    @_native_runtime_manifold_bridge.native_lifecycle
    def transform(self, X):
        """Embed new points.

        Each query is written as a weighted combination of its nearest
        training points, and the same weights are applied to their
        embeddings.

        Parameters
        ----------
        X : array-like of shape (n_queries, n_features)

        Returns
        -------
        ndarray of shape (n_queries, n_components), float32
        """
        return _NATIVE(self, "family_mani_lle_transform",
                       (None, None, X), _NATIVE_CONTEXT)


# The compiled family owner, connected once at import: every public method
# of Isomap, ClassicalMDS, MDS and LocallyLinearEmbedding is one native call
# (bindings/mani_decomp_native_door.mojo). Its table: the metric kinds (the native
# kit, bindings/mani_kit_door.mojo, never reads the Python _M / _DevBuf classes).
_NATIVE, _NATIVE_CONTEXT = _native_runtime_manifold_bridge.connect("_mojolearn_x_decomp")
_native_family_bridge.tables(family_mani_pd_kind=dict(_PD_KIND))

# glue: a manifold MEMBER (core/xdecomp_member.mojo kinds 16-18) resolves its route through the
# x_decomp entry tables of the shared family context (`decomp_bindings`, and `decomp_cpu_bindings`
# for device="cpu"), which the dictionary-learning owner's connection enters
# (`_decomp_dl`, providers/python/member_xdecomp_boundary_door.mojo `_mani_route`). The single hub
# module ran that connection at every import of these classes; it runs here, once, after this
# owner's own connection, as it did there. Its other owners (IncrementalPCA, the decomposition
# owner, PLS, MinCovDet, ALS, linear algebra) write only their own contexts, so they are not needed.
from . import _decomp_dl  # noqa: E402,F401
