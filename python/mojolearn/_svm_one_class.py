# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""OneClassSVM: the kernel family's one-class SVM (bindings/svc_ocsvm_native_door.mojo),
built on the x_neighbors kernel primitives.

Its public name is held by `_expansion_neighbors.py` (and `svm`), which
imports this module; `_neighbors_common.py` holds the base, the kernel codes
and the import-time A/B arm it reads.
"""
# glue: once at import: the class keeps `mojolearn._expansion_neighbors` as its
# module (`_neighbors_common`).
globals()["__name__"] = __package__ + "._expansion_neighbors"
from . import _native_family_bridge
from ._neighbors_common import _OP, _KERNELS, _OLD_ITEMS, _XNeighbors

# The family owner, connected once at import with the kernel door (its
# `family_svc_*` operations); the same entry and context as every neighbors
# module's (`_native_family_bridge.connect`).
_NATIVE, _NATIVE_CONTEXT = _native_family_bridge.connect("kernel")

# ====================================================================== OneClassSVM
# Reference: scikit-learn `svm/_classes.py` (OneClassSVM) over libsvm
# `svm.cpp` (`solve_one_class`, `Solver::Solve` with WSS3 working-set
# selection, `calculate_rho`). On the GPU each SMO iteration is three grid
# launches (x_neighbors/ocsvm_dev.mojo); the host column runs the same
# order as one item (x_neighbors/items.mojo `ocsvm_smo_item`) over the kernel matrix,
# in float32 with the pinned spellings (DEVIATION 5200; libsvm is double).
# `sample_weight` is libsvm's per-sample bound C_i (remove_zero_weight first).
# Callable kernels are refused (a user arithmetic outside the pinned items).
class OneClassSVM(_XNeighbors):
    """Unsupervised outlier detection with the nu one-class SVM.

    Learns a boundary around the training data with libsvm's SMO solver for
    the one-class problem, following scikit-learn's ``OneClassSVM``.
    Computation is float32 (libsvm uses float64). No shrinking heuristic is
    used and the whole kernel matrix is formed, so ``shrinking`` and
    ``cache_size`` change nothing.

    Parameters
    ----------
    kernel : {'rbf', 'linear', 'poly', 'sigmoid', 'precomputed'}, default 'rbf'
        Kernel. With ``'precomputed'``, ``fit`` takes the n x n Gram matrix
        and later calls take the n_test x n_train kernel against the training
        rows. Callable kernels and other names raise ``NotImplementedError``.
    degree : int, default 3
        Degree of the ``'poly'`` kernel.
    gamma : {'scale', 'auto'} or float, default 'scale'
        Kernel coefficient. ``'scale'`` is ``1 / (n_features * X.var())``
        (1.0 when the variance is zero); ``'auto'`` is ``1 / n_features``.
    coef0 : float, default 0.0
        Independent term of the ``'poly'`` and ``'sigmoid'`` kernels.
    tol : float, default 1e-3
        Stopping tolerance of the solver.
    nu : float, default 0.5
        Upper bound on the fraction of training errors and lower bound on the
        fraction of support vectors, in (0, 1].
    shrinking : bool, default True
        Accepted for scikit-learn compatibility; unused.
    cache_size : float, default 200
        Accepted for scikit-learn compatibility; unused.
    verbose : bool, default False
        Accepted for scikit-learn compatibility; unused.
    max_iter : int, default -1
        Iteration limit of the solver; -1 means 10,000,000.
    numeric_mode : {'identical', 'fast'} or None, default None
        Numeric mode for this estimator. None uses
        the process default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device,
        ``'cpu'`` runs on the CPU and ``'gpu'`` requires a GPU installation.
        Other values raise ``ValueError``.

    Attributes
    ----------
    support_ : Array of shape (n_SV,), int32
        Indices of the support vectors in the training data.
    support_vectors_ : Array of shape (n_SV, n_features)
        Support vectors (shape (n_SV, 0) for a precomputed kernel).
    dual_coef_ : Array of shape (1, n_SV)
        Coefficients of the support vectors.
    intercept_ : Array of shape (1,)
        Constant in the decision function.
    offset_ : float
        Offset subtracted from ``score_samples`` to give ``decision_function``.
    n_iter_ : int
        Solver iterations run.
    n_features_in_ : int
        Number of features seen in ``fit``.
    fit_status_ : int
        0 when fitted.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> X = np.random.default_rng(0).random((1000, 8), dtype=np.float32)
    >>> model = mojolearn.OneClassSVM(nu=0.1).fit(X)
    >>> labels = model.predict(X)
    """
    # One-call native public methods: the family owner runs the whole lifecycle
    # (providers/python/family_public_lifecycle_pyapi_door.mojo); no _mode wrappers.
    _mojolearn_native_public = True
    # scikit-learn tags, read by `_mode.sklearn_tags`
    _estimator_type = "outlier_detector"
    # Runs as a native member of a meta-estimator: (member family, kind) of
    # core/member_families.mojo (MEMBER_FAMILY_XNEIGHBORS = 12) and core/xneighbors_member.mojo.
    _mojolearn_member = (12, 2)
    #: This class takes `device=` (lane vdf-meta): every public method takes its
    #: x_neighbors module from the estimator's device route (the shared estimator
    #: door, bindings/family_native_door.mojo `estimator_arguments`, then
    #: bindings/svc_ocsvm_boundary_unpack.mojo `oc_binding_unpack`) and its label
    #: step from `labels_scope`; the check builds its other side as the same
    #: estimator on the other device, in this process.
    _mojolearn_device = True

    def __init__(self, *, kernel="rbf", degree=3, gamma="scale", coef0=0.0, tol=1e-3, nu=0.5,
                 shrinking=True, cache_size=200, verbose=False, max_iter=-1, numeric_mode=None):
        self.kernel = kernel
        self.degree = degree
        self.gamma = gamma
        self.coef0 = coef0
        self.tol = tol
        self.nu = nu
        self.shrinking = shrinking
        self.cache_size = cache_size
        self.verbose = verbose
        self.max_iter = max_iter
        self.numeric_mode = numeric_mode

    def fit(self, X, y=None, sample_weight=None):
        """Fit the one-class SVM.

        Parameters
        ----------
        X : array-like or scipy.sparse matrix of shape (n_samples, n_features)
            Training data, or the (n_samples, n_samples) Gram matrix for
            ``kernel='precomputed'``. Sparse input is densified.
        y : None
            Ignored.
        sample_weight : array-like of shape (n_samples,) or None, default None
            Per-sample weights that scale each sample's bound, as libsvm does.
            Samples of weight 0 are dropped; negative weights raise
            ``ValueError``, and so do all-zero weights.

        Returns
        -------
        self : OneClassSVM
            The fitted estimator.
        """
        return _NATIVE(self, _OP.family_svc_ocsvm_fit, (None, X, sample_weight), _NATIVE_CONTEXT)

    def score_samples(self, X):
        """Raw scoring function of the samples (not shifted by ``offset_``).

        Parameters
        ----------
        X : array-like of shape (n_queries, n_features)
            Samples, or the (n_queries, n_train) kernel for
            ``kernel='precomputed'``.

        Returns
        -------
        scores : Array of shape (n_queries,), float64
        """
        return _NATIVE(self, _OP.family_svc_ocsvm_score_samples, (None, X), _NATIVE_CONTEXT)

    def decision_function(self, X):
        """Signed distance to the boundary: ``score_samples(X) - offset_``.

        Positive for inliers, negative for outliers.

        Parameters
        ----------
        X : array-like of shape (n_queries, n_features)
            Samples (or kernel rows for ``kernel='precomputed'``).

        Returns
        -------
        scores : Array of shape (n_queries,), float64
        """
        return _NATIVE(self, _OP.family_svc_ocsvm_decision, (None, X), _NATIVE_CONTEXT)

    def predict(self, X):
        """Label samples as inliers (1) or outliers (-1).

        Parameters
        ----------
        X : array-like of shape (n_queries, n_features)
            Samples (or kernel rows for ``kernel='precomputed'``).

        Returns
        -------
        labels : Array of shape (n_queries,), int64
        """
        return _NATIVE(self, _OP.family_svc_ocsvm_predict, (None, X), _NATIVE_CONTEXT)

    def fit_predict(self, X, y=None):
        """Fit on X and label X: ``fit(X).predict(X)``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data.
        y : None
            Ignored.

        Returns
        -------
        labels : Array of shape (n_samples,), int64
            1 for inliers, -1 for outliers.
        """
        return _NATIVE(self, _OP.family_svc_ocsvm_fit_predict, (None, X), _NATIVE_CONTEXT)


# OneClassSVM's public methods are one call into the compiled SVM family
# owner (bindings/svc_ocsvm_native_door.mojo); it reads this module's x_neighbors
# kernel codes and the MOJOLEARN_XN_OLD_ITEMS arm.
_native_family_bridge.tables(family_svc_xn_kernels=dict(_KERNELS), family_svc_xn_old_items=_OLD_ITEMS)


# glue: once at import. The neighbors door holds this class's public name;
# imported first, this module imports it, and it imports every neighbors
# algorithm module (this one included).
import importlib as _importlib  # noqa: E402
_importlib.import_module(__package__ + "._expansion_neighbors")

