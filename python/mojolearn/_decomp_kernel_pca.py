# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""KernelPCA: the decomposition family's kernel PCA (bindings/kpca_native_door.mojo
through the decomposition owner door), built on the x_neighbors kernel
primitives, and its owner connection.

Its public name is held by `_expansion_neighbors.py` (and `decomposition`),
which imports this module; `_neighbors_common.py` holds the base, the kernel
codes and the import-time A/B arm it reads.
"""
from . import _native_family_bridge
from ._neighbors_common import _NATIVE, _NATIVE_CONTEXT, _OP, _KERNELS, _OLD_ITEMS, _XNeighbors

# Reference: scikit-learn `decomposition/_kernel_pca.py` (1.9.0) with
# `preprocessing.KernelCenterer`: the kernel matrix, centered in their
# order, the dense eigendecomposition (eigen_solver 'dense'; here
# x_decomp's eigh, ascending, then
# sklearn's `svd_flip(u, None)` sign rule), eigenvalues
# below zero set to zero, components sorted by decreasing eigenvalue (equal
# eigenvalues: the higher solver index first, as their reversed argsort),
# zero components removed when n_components is None or remove_zero_eig.
# Every eigen_solver is served by the dense solve (DEVIATION 5202: arpack
# and randomized are approximations of it), except the top-k Lanczos route
# for eigen_solver='auto', n > 200 and 0 < n_components < 10 (falls back to
# the dense solve when its basis does not converge).
class KernelPCA(_XNeighbors):
    """Kernel principal component analysis.

    Non-linear dimensionality reduction: forms the kernel matrix of the
    training data, centers it, and projects onto its leading eigenvectors,
    following scikit-learn's ``KernelPCA``. Negative eigenvalues are set to
    zero, components are sorted by decreasing eigenvalue, and each
    eigenvector's sign is fixed so its largest-magnitude entry is positive.
    Computation is float32.

    With ``eigen_solver='auto'``, more than 200 samples and
    ``0 < n_components < 10``, the top components come from an iterative
    (Lanczos) solver; every other case, including ``'arpack'`` and
    ``'randomized'``, uses an exact dense eigendecomposition.

    Parameters
    ----------
    n_components : int or None, default None
        Number of components. None keeps every component with a positive
        eigenvalue.
    kernel : str, default 'linear'
        ``'linear'``, ``'poly'`` (or ``'polynomial'``), ``'rbf'``,
        ``'sigmoid'``, ``'laplacian'``, ``'cosine'``, ``'chi2'``,
        ``'additive_chi2'`` or ``'precomputed'`` (``fit`` then takes the
        n x n Gram matrix and ``transform`` the n_queries x n_train kernel).
        Callable kernels raise ``NotImplementedError``.
    gamma : float or None, default None
        Kernel coefficient; None means ``1 / n_features``.
    degree : int, default 3
        Degree of the ``'poly'`` kernel.
    coef0 : float, default 1
        Independent term of the ``'poly'`` and ``'sigmoid'`` kernels.
    kernel_params : dict or None, default None
        Not supported; a non-empty value raises ``NotImplementedError``.
    eigen_solver : str, default 'auto'
        ``'auto'`` may use the iterative solver described above; any other
        value uses the dense solver.
    tol, max_iter, iterated_power, random_state, copy_X, n_jobs
        Accepted for scikit-learn compatibility; unused.
    remove_zero_eig : bool, default False
        Drop components with zero eigenvalue even when ``n_components`` is
        set.
    numeric_mode : {'identical', 'fast'} or None, default None
        Numeric mode for this estimator. None uses
        the process default.

    Attributes
    ----------
    eigenvalues_ : Array of shape (n_components,)
        Eigenvalues of the centered kernel matrix, decreasing.
    eigenvectors_ : Array of shape (n_samples, n_components)
        Eigenvectors of the centered kernel matrix.
    n_features_in_ : int
        Number of features seen in ``fit``.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> X = np.random.default_rng(0).random((1000, 8), dtype=np.float32)
    >>> Z = mojolearn.KernelPCA(n_components=2, kernel="rbf").fit_transform(X)
    """
    # One-call native public methods: the family owner runs the whole lifecycle
    # (providers/python/family_public_lifecycle_pyapi_door.mojo); no _mode wrappers.
    _mojolearn_native_public = True
    #: `device=None | "gpu" | "cpu"`: a field of the compiled field-only constructor, read once into
    #: the estimator's native route (bindings/kpca_native_door.mojo); the check
    #: runs the same estimator on the other device, in this process.
    _mojolearn_device = True
    # Runs as a native member of a meta-estimator: (member family, kind) of
    # core/member_families.mojo (MEMBER_FAMILY_XNEIGHBORS = 12) and core/xneighbors_member.mojo.
    _mojolearn_member = (12, 3)

    def __init__(self, n_components=None, *, kernel="linear", gamma=None, degree=3, coef0=1,
                 kernel_params=None, alpha=1.0, fit_inverse_transform=False, eigen_solver="auto",
                 tol=0, max_iter=None, iterated_power="auto", remove_zero_eig=False,
                 random_state=None, copy_X=True, n_jobs=None, numeric_mode=None):
        self.n_components = n_components
        self.kernel = kernel
        self.gamma = gamma
        self.degree = degree
        self.coef0 = coef0
        self.kernel_params = kernel_params
        self.alpha = alpha
        self.fit_inverse_transform = fit_inverse_transform
        self.eigen_solver = eigen_solver
        self.tol = tol
        self.max_iter = max_iter
        self.iterated_power = iterated_power
        self.remove_zero_eig = remove_zero_eig
        self.random_state = random_state
        self.copy_X = copy_X
        self.n_jobs = n_jobs
        self.numeric_mode = numeric_mode

    def fit(self, X, y=None):
        """Fit the model on the training data.

        Parameters
        ----------
        X : array-like or scipy.sparse matrix of shape (n_samples, n_features)
            Training data, or the (n_samples, n_samples) Gram matrix for
            ``kernel='precomputed'``. Sparse input is densified.
        y : None
            Ignored.

        Returns
        -------
        self : KernelPCA
            The fitted estimator.
        """
        return _KPCA_CALL(self, "fit", (X,), _KPCA_CONTEXT)

    def vendor_used(self):
        """The backend this estimator runs on.

        Returns
        -------
        str
            ``'metal'``, ``'cuda'``, ``'hip'`` or ``'cpu'``.
        """
        return _KPCA_CALL(self, "vendor_used", (), _KPCA_CONTEXT)

    def numeric_mode_used(self):
        """The numeric mode this estimator runs in.

        Returns
        -------
        str
            ``'identical'`` or ``'fast'``, read from the compiled binary the
            estimator uses, not from the argument it was given.
        """
        return _KPCA_CALL(self, "numeric_mode_used", (), _KPCA_CONTEXT)

    def fit_transform(self, X, y=None, **params):
        """Fit the model and return the projection of the training data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data (or the Gram matrix for ``kernel='precomputed'``).
        y : None
            Ignored.
        **params
            Ignored.

        Returns
        -------
        X_new : Array of shape (n_samples, n_components), float32
        """
        return _KPCA_CALL(self, "fit_transform", (X,), _KPCA_CONTEXT)

    def transform(self, X):
        """Project new samples onto the fitted components.

        Parameters
        ----------
        X : array-like of shape (n_queries, n_features)
            Samples, or for ``kernel='precomputed'`` the (n_queries, n_train)
            kernel against the training rows (a different column count raises
            ``ValueError``).

        Returns
        -------
        X_new : Array of shape (n_queries, n_components), float32
        """
        return _KPCA_CALL(self, "transform", (X,), _KPCA_CONTEXT)

    def inverse_transform(self, X):
        # Not implemented; listed in docs-site/api_exclude.txt (omitted from the docs).
        raise NotImplementedError("KernelPCA: inverse_transform() is not implemented (it needs the learned "
                                  "pre-image map of fit_inverse_transform=True, which is not implemented)")

    def get_feature_names_out(self, input_features=None):
        """Output feature names: ``kernelpca0``, ``kernelpca1``, ...

        Parameters
        ----------
        input_features : None
            Ignored.

        Returns
        -------
        names : list of str
        """
        return _NATIVE(self, _OP.family_xn_names_kpca, (input_features,), _NATIVE_CONTEXT)



# The compiled owner of KernelPCA's fit, fit_transform and transform
# (bindings/kpca_native_door.mojo through the decomposition owner door).
from . import _native_decomp_bridge  # noqa: E402
_KPCA_CALL, _KPCA_CONTEXT = _native_decomp_bridge.connect_public(
    {"KernelPCA": KernelPCA}, neighbors=True,
    metadata={"kpca_kernels": dict(_KERNELS), "kpca_old_items": _OLD_ITEMS})
# The same context, for KernelPCA's member boundary (providers/python/member_xneighbors_boundary_door.mojo
# `_kpca_context`): a member reads the tables and switches the estimator's own doors read.
_native_family_bridge.tables(family_xn_kpca_context=_KPCA_CONTEXT)


# glue: once at import. The neighbors door holds this class's public name;
# imported first, this module imports it, and it imports every neighbors
# algorithm module (this one included).
from . import _expansion_neighbors  # noqa: E402,F401
