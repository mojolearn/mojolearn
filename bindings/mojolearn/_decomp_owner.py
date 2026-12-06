# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The estimators of the decomposition owner (bindings/decomp_native_door.mojo): GaussianRandomProjection,
SparseRandomProjection, NMF, FastICA, FactorAnalysis, LatentDirichletAllocation, and the import-time
connection of that owner.

Moved whole out of `_expansion_decomp.py` (lane py-algo-b3, 2026-11-28); `_expansion_decomp`,
`mojolearn.random_projection` and `mojolearn.<name>` still name these classes.
"""
from ._decomp_common import _Base, _DeviceDoor, _DEVICE_DOORS
from ._feature_names import names_rule, PREFIXED

__all__ = ["GaussianRandomProjection", "SparseRandomProjection", "NMF", "FastICA", "FactorAnalysis",
           "LatentDirichletAllocation"]


# ================================================================ random projection
# TOMBSTONE: _seed_of (helper of the deleted _rsvd_core) deleted 2026-11-08 by bddde2ea2e; code recoverable at 41ffcec665.
# Restore: git apply experiments/removed/dead_python_loops.patch


class _RandomProjection(_DeviceDoor, _Base):
    """sklearn `random_projection.py::BaseRandomProjection`. The matrix is
    drawn from the lane's counter-based Philox stream (x_decomp/cells.mojo
    `rand_cell`), not numpy's generator: the same `random_state` gives the
    same matrix on every box, and a different one than sklearn's."""
    # One native call per public method; its owner runs the whole lifecycle
    # (bindings/decomp_public_lifecycle_unpack.mojo), so `_mode` installs no wrappers.
    _mojolearn_native_public = True


    # The fitted matrix lives in the native owner's `_rp_components` field
    # (a view of the XDecomp member state's block, bindings/member_xdecomp_boundary_door.mojo
    # `rp_public_*`); reading, assigning and pickling it are each
    # one native call.
    @property
    def components_(self):
        """The random projection matrix, shape (n_components, n_features)."""
        return _DECOMP_CALL(self, "components", (), _DECOMP_CONTEXT)

    @components_.setter
    def components_(self, v):
        return _DECOMP_CALL(self, "set_components", (v,), _DECOMP_CONTEXT)

    def __getstate__(self):
        return _DECOMP_CALL(self, "getstate", (), _DECOMP_CONTEXT)

    def fit(self, X, y=None):
        """Draw the projection matrix for X's shape.

        Only X's shape is used (and X must be finite); the values are not.

        Parameters
        ----------
        X : array-like or scipy.sparse matrix of shape (n_samples, n_features)
        y : ignored

        Returns
        -------
        self

        Raises
        ------
        ValueError
            If X is empty or non-finite, ``n_components`` is not positive, or
            ``n_components="auto"`` gives a dimension larger than
            ``n_features``.
        TypeError
            If ``random_state`` is not None or an int.
        """
        return _DECOMP_CALL(self, "fit", (X,), _DECOMP_CONTEXT)

    #: Output names `<class name lowercased><i>`, scikit-learn's (bindings/feature_names_pack.mojo; the count
    #: is the fitted `n_components_`, as `components_` is made on its first read); with it both random
    #: projections have `set_output`.
    get_feature_names_out = names_rule(PREFIXED, "n_components_", 0)

    def transform(self, X):
        """Project X: ``X @ components_.T``.

        Parameters
        ----------
        X : array-like or scipy.sparse matrix of shape (n_samples, n_features)

        Returns
        -------
        ndarray of shape (n_samples, n_components), float32
            Always a dense array.

        Raises
        ------
        ValueError
            If X has the wrong number of features or is non-finite.
        """
        return _DECOMP_CALL(self, "transform", (X,), _DECOMP_CONTEXT)

    def fit_transform(self, X, y=None):
        """Fit to X, then return ``transform(X)``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data.
        y : ignored

        Returns
        -------
        ndarray of shape (n_samples, n_components), float32
        """
        return _DECOMP_CALL(self, "fit_transform", (X,), _DECOMP_CONTEXT)

    def inverse_transform(self, X):
        """Map projected data back with the pseudo-inverse of the components.

        With ``compute_inverse_components=True`` the pseudo-inverse stored at
        fit (``inverse_components_``) is used; otherwise it is computed from
        ``components_`` at the first call and kept for later calls until the
        next fit (it is not saved with the model and not exposed as
        ``inverse_components_``). Both give the same values. After that first
        call ``components_`` is read-only; assigning a new array to it is
        allowed and the pseudo-inverse is computed again.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_components)

        Returns
        -------
        ndarray of shape (n_samples, n_features), float32
        """
        return _DECOMP_CALL(self, "inverse_transform", (X,), _DECOMP_CONTEXT)


# Box-Muller on the Philox stream.
class GaussianRandomProjection(_RandomProjection):
    """Reduce dimension with a Gaussian random matrix.

    Follows scikit-learn's ``GaussianRandomProjection``: each component entry
    is drawn from N(0, 1 / n_components).

    Parameters
    ----------
    n_components : int or "auto", default "auto"
        Target dimension. ``"auto"`` uses
        ``johnson_lindenstrauss_min_dim(n_samples, eps=eps)``.
    eps : float, default 0.1
        Distortion bound used by ``n_components="auto"`` through
        :func:`johnson_lindenstrauss_min_dim`.
    compute_inverse_components : bool, default False
        Compute ``inverse_components_`` (the pseudo-inverse of the
        components) in ``fit`` and keep it for ``inverse_transform``;
        without it ``inverse_transform`` computes it at its first call. Raises
        ValueError if the components are rank deficient.
    random_state : int or None, default None
        Seed of mojolearn's counter-based random generator; None means 0.
        The same seed gives the same matrix on every device, but not the
        matrix scikit-learn draws for that seed.
    numeric_mode : {"identical", "fast"} or None, default None
        Numeric mode for this estimator. None uses the package default
        (``"identical"`` unless changed). In ``identical`` mode, Mojolearn returns
        the same bits on Apple, NVIDIA and AMD GPUs.

    Attributes
    ----------
    components_ : ndarray of shape (n_components, n_features)
    inverse_components_ : ndarray of shape (n_features, n_components)
        Only with ``compute_inverse_components=True``.
    n_components_ : int
    n_features_in_ : int

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> X = np.random.default_rng(0).random((1000, 64), dtype=np.float32)
    >>> model = mojolearn.GaussianRandomProjection(n_components=8, random_state=0).fit(X)
    >>> model.transform(X).shape
    (1000, 8)
    """
    _device_door = "decomp"
    _parameters = ("n_components", "eps", "compute_inverse_components", "random_state", "numeric_mode", "device")
    #: The member ABI mark (family 32 XDecomp, kind 5; core/xdecomp_member.mojo).
    _mojolearn_member = (32, 5)

    def __init__(self, n_components="auto", *, eps=0.1, compute_inverse_components=False, random_state=None,
                 numeric_mode=None, device=None):
        if device is not None:
            self._device_set(device)
        self.n_components, self.eps = n_components, eps
        self.compute_inverse_components, self.random_state = compute_inverse_components, random_state
        self.numeric_mode = numeric_mode
        self.device = device


# Achlioptas / Li et al.
class SparseRandomProjection(_RandomProjection):
    """Reduce dimension with a sparse random matrix.

    Follows scikit-learn's ``SparseRandomProjection``: each entry is
    ``+sqrt(1/density)/sqrt(n_components)`` or its negative with probability
    ``density/2`` each, and 0 otherwise. The components are stored as a dense
    array, and ``transform`` always returns a dense array.

    Parameters
    ----------
    n_components : int or "auto", default "auto"
        Target dimension. ``"auto"`` uses
        ``johnson_lindenstrauss_min_dim(n_samples, eps=eps)``.
    density : float or "auto", default "auto"
        Fraction of nonzero entries, in (0, 1]. ``"auto"`` is
        ``1 / sqrt(n_features)``. Out-of-range values raise ValueError.
    dense_output : bool, default False
        Accepted for scikit-learn compatibility; the output is always dense.
    eps : float, default 0.1
        Distortion bound used by ``n_components="auto"`` through
        :func:`johnson_lindenstrauss_min_dim`.
    compute_inverse_components : bool, default False
        Compute ``inverse_components_`` (the pseudo-inverse of the
        components) in ``fit`` and keep it for ``inverse_transform``;
        without it ``inverse_transform`` computes it at its first call. Raises
        ValueError if the components are rank deficient.
    random_state : int or None, default None
        Seed of mojolearn's counter-based random generator; None means 0.
        The same seed gives the same matrix on every device, but not the
        matrix scikit-learn draws for that seed.
    numeric_mode : {"identical", "fast"} or None, default None
        Numeric mode for this estimator. None uses the package default
        (``"identical"`` unless changed). In ``identical`` mode, Mojolearn returns
        the same bits on Apple, NVIDIA and AMD GPUs.

    Attributes
    ----------
    components_ : ndarray of shape (n_components, n_features)
    inverse_components_ : ndarray of shape (n_features, n_components)
        Only with ``compute_inverse_components=True``.
    density_ : float
    n_components_ : int
    n_features_in_ : int

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> X = np.random.default_rng(0).random((1000, 64), dtype=np.float32)
    >>> model = mojolearn.SparseRandomProjection(n_components=8, random_state=0).fit(X)
    >>> model.transform(X).shape
    (1000, 8)
    """
    _device_door = "decomp"
    _parameters = ("n_components", "density", "eps", "dense_output", "compute_inverse_components",
                   "random_state", "numeric_mode", "device")
    #: The member ABI mark (family 32 XDecomp, kind 6; core/xdecomp_member.mojo).
    _mojolearn_member = (32, 6)

    def __init__(self, n_components="auto", *, density="auto", eps=0.1, dense_output=False,
                 compute_inverse_components=False, random_state=None, numeric_mode=None, device=None):
        if device is not None:
            self._device_set(device)
        self.n_components, self.density, self.eps, self.dense_output = n_components, density, eps, dense_output
        self.compute_inverse_components, self.random_state = compute_inverse_components, random_state
        self.numeric_mode = numeric_mode
        self.device = device


# ================================================================ NMF
# Reference: scikit-learn `decomposition/_nmf.py`: `_initialize_nmf`,
# `_fit_multiplicative_update` with `_multiplicative_update_w/_h` for
# beta_loss='frobenius', and `_fit_coordinate_descent` with
# `_cdnmf_fast.pyx::_update_cdnmf_fast`. The NNDSVD SVD is exact (through
# the Gram eigh) where sklearn calls randomized_svd. 'random' init and
# shuffle use the lane's Philox stream, not numpy's. A general float beta
# is refused by name.
class NMF(_DeviceDoor, _Base):
    """Non-negative matrix factorization ``X ~ W @ H``.

    Follows scikit-learn's ``NMF``: finds non-negative ``W`` (n_samples,
    n_components) and ``H`` (n_components, n_features) minimizing the chosen
    beta divergence plus optional L1/L2 penalties. The NNDSVD initializations
    use an exact SVD rather than scikit-learn's randomized one, and random
    draws come from mojolearn's own generator, so results differ slightly
    from scikit-learn's for the same seed.

    Parameters
    ----------
    n_components : int, "auto" or None, default "auto"
        Number of components. ``"auto"`` or None uses ``n_features`` (with
        ``init="custom"``, the number of rows of the given ``H``).
    init : {"random", "nndsvd", "nndsvda", "nndsvdar", "custom"} or None, default None
        Initialization. None uses ``"nndsvda"`` when ``n_components <=
        min(n_samples, n_features)``, else ``"random"``. The NNDSVD variants
        need ``n_components <= min(n_samples, n_features)``. ``"custom"``
        takes ``W`` and ``H`` from ``fit_transform``.
    solver : {"cd", "mu"}, default "cd"
        Coordinate descent or multiplicative update.
    beta_loss : {"frobenius", "kullback-leibler", "itakura-saito"}, default "frobenius"
        Divergence to minimize; the last two need ``solver="mu"``. The
        numbers 2, 1 and 0 are accepted for the same three; any other float
        beta raises ValueError.
    tol : float, default 1e-4
        Stopping tolerance.
    max_iter : int, default 200
        Maximum number of iterations.
    random_state : int or None, default None
        Seed for ``"random"`` and ``"nndsvdar"`` initialization and for
        ``shuffle``; None means 0. Not scikit-learn's random stream.
    alpha_W : float, default 0.0
        Regularization strength on ``W``.
    alpha_H : float or "same", default "same"
        Regularization strength on ``H``; ``"same"`` uses ``alpha_W``.
    l1_ratio : float, default 0.0
        Mix of L1 (1.0) and L2 (0.0) regularization.
    verbose : int, default 0
        Accepted for scikit-learn compatibility; nothing is printed.
    shuffle : bool, default False
        Visit coordinates in random order in each ``"cd"`` sweep.
    numeric_mode : {"identical", "fast"} or None, default None
        Numeric mode for this estimator. None uses the package default
        (``"identical"`` unless changed). In ``identical`` mode, Mojolearn returns
        the same bits on Apple, NVIDIA and AMD GPUs.

    Attributes
    ----------
    components_ : ndarray of shape (n_components, n_features)
        The factor ``H``.
    n_components_ : int
    n_iter_ : int
    reconstruction_err_ : float
        Beta divergence between X and ``W @ H`` (square-rooted, as in
        scikit-learn).
    fit_loop_ : tuple of (int, float)
        The number of iterations the last fit ran (update iterations, ``n_iter_``) and the time in
        milliseconds its iteration loop took, from the start of the first
        iteration to the end of the last.
    n_features_in_ : int

    Raises
    ------
    ValueError
        If X has negative values, or an unsupported solver, init or
        beta_loss is requested.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> X = np.random.default_rng(0).random((1000, 8), dtype=np.float32)
    >>> model = mojolearn.NMF(n_components=3, random_state=0)
    >>> W = model.fit_transform(X)
    >>> H = model.components_
    """
    # One native call per public method; its owner runs the whole lifecycle
    # (bindings/decomp_public_lifecycle_unpack.mojo), so `_mode` installs no wrappers.
    _mojolearn_native_public = True

    # scikit-learn tags, read by `_mode.sklearn_tags`
    _sklearn_input_tags = {"positive_only": True}
    _device_door = "decomp"
    _parameters = ("n_components", "init", "solver", "beta_loss", "tol", "max_iter", "random_state",
                   "alpha_W", "alpha_H", "l1_ratio", "verbose", "shuffle", "numeric_mode", "device")
    #: The member ABI mark (family 32 XDecomp, kind 3): model selection and
    #: the meta-estimators run this class through its native member entry
    #: (core/xdecomp_member.mojo). init='custom' is refused as a member.
    _mojolearn_member = (32, 3)


    def __init__(self, n_components="auto", *, init=None, solver="cd", beta_loss="frobenius", tol=1e-4,
                 max_iter=200, random_state=None, alpha_W=0.0, alpha_H="same", l1_ratio=0.0, verbose=0,
                 shuffle=False, numeric_mode=None, device=None):
        if device is not None:
            self._device_set(device)
        self.n_components, self.init, self.solver, self.beta_loss = n_components, init, solver, beta_loss
        self.tol, self.max_iter, self.random_state = tol, max_iter, random_state
        self.alpha_W, self.alpha_H, self.l1_ratio = alpha_W, alpha_H, l1_ratio
        self.verbose, self.shuffle, self.numeric_mode = verbose, shuffle, numeric_mode
        self.device = device

    # ---- setup
    # ---- solvers
    def fit_transform(self, X, y=None, W=None, H=None):
        """Fit the model and return ``W``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Non-negative data.
        y : ignored
        W : array-like of shape (n_samples, n_components), optional
            Starting ``W``; used only with ``init="custom"``.
        H : array-like of shape (n_components, n_features), optional
            Starting ``H``; used only with ``init="custom"``.

        Returns
        -------
        ndarray of shape (n_samples, n_components), float32
        """
        return _DECOMP_CALL(self, "fit_transform", (X, W, H), _DECOMP_CONTEXT)

    def fit(self, X, y=None, **params):
        """Fit the model.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Non-negative data.
        y : ignored
        **params
            ``W`` and ``H`` for ``init="custom"``, as in ``fit_transform``.

        Returns
        -------
        self
        """
        return _DECOMP_CALL(self, "fit", (X, params), _DECOMP_CONTEXT)

    #: Output names `nmf0`, ..., scikit-learn's (bindings/feature_names_pack.mojo); with it the class has
    #: `set_output`.
    get_feature_names_out = names_rule(PREFIXED, "components_", 0)

    def transform(self, X):
        """Solve for ``W`` with the fitted ``H`` held fixed.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Non-negative data.

        Returns
        -------
        ndarray of shape (n_samples, n_components), float32
        """
        return _DECOMP_CALL(self, "transform", (X,), _DECOMP_CONTEXT)

    def inverse_transform(self, X):
        """Return ``X @ components_``, the data reconstructed from ``W``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_components)
            A ``W`` matrix.

        Returns
        -------
        ndarray of shape (n_samples, n_features), float32
        """
        return _DECOMP_CALL(self, "inverse_transform", (X,), _DECOMP_CONTEXT)


# ================================================================ FastICA
# Reference: scikit-learn `decomposition/_fastica.py`: `_fit_transform`,
# `_ica_par`, `_ica_def`, `_sym_decorrelation`, `_gs_decorrelation`,
# `_logcosh`, `_exp`, `_cube`. The whitening SVD is the eigendecomposition
# of X^T X (both of sklearn's whiten_solver values take this route); a
# singular value below 10 float32 eps is clamped there, as sklearn's 'eigh'
# solver clamps it. w_init defaults to a draw from the lane's Philox
# stream, not numpy's. A callable `fun` is refused by name.
class FastICA(_DeviceDoor, _Base):
    """Independent component analysis with the FastICA algorithm.

    Follows scikit-learn's ``FastICA``. Whitening always uses the
    eigendecomposition of ``X.T @ X`` (``whiten_solver`` is accepted but both
    values take this route), and the default starting matrix is drawn from
    mojolearn's own generator, so results can differ from scikit-learn's for
    the same seed.

    Parameters
    ----------
    n_components : int or None, default None
        Number of components; None, or a value above ``min(n_samples,
        n_features)``, uses ``min(n_samples, n_features)``. Ignored when
        ``whiten=False``.
    algorithm : {"parallel", "deflation"}, default "parallel"
        Estimate all components together, or one at a time.
    whiten : {"unit-variance", "arbitrary-variance"} or False, default "unit-variance"
        Whitening strategy; False assumes X is already whitened.
    fun : {"logcosh", "exp", "cube"}, default "logcosh"
        Contrast function. A callable is not supported.
    fun_args : dict or None, default None
        For ``"logcosh"``, ``{"alpha": a}`` with ``1 <= a <= 2`` (default 1.0).
    max_iter : int, default 200
        Maximum number of iterations.
    tol : float, default 1e-4
        Convergence tolerance.
    w_init : array-like of shape (n_components, n_components) or None, default None
        Starting unmixing matrix; None draws one from ``random_state``.
    whiten_solver : {"svd", "eigh"}, default "svd"
        Accepted for scikit-learn compatibility; see above.
    random_state : int or None, default None
        Seed for the default ``w_init``; None means 0.
    numeric_mode : {"identical", "fast"} or None, default None
        Numeric mode for this estimator. None uses the package default
        (``"identical"`` unless changed). In ``identical`` mode, Mojolearn returns
        the same bits on Apple, NVIDIA and AMD GPUs.

    Attributes
    ----------
    components_ : ndarray of shape (n_components, n_features)
        Unmixing matrix applied by ``transform``.
    mixing_ : ndarray of shape (n_features, n_components)
        Pseudo-inverse of ``components_``.
    mean_ : ndarray of shape (n_features,)
        Only when whitening.
    whitening_ : ndarray of shape (n_components, n_features)
        Only when whitening.
    n_iter_ : int
    fit_loop_ : tuple of (int, float)
        The number of iterations the last fit ran (fixed-point iterations, ``n_iter_``) and the time in
        milliseconds its iteration loop took, from the start of the first
        iteration to the end of the last.
    n_features_in_ : int

    Raises
    ------
    ValueError
        For an unsupported ``algorithm``, ``whiten`` or ``fun``, ``alpha``
        outside [1, 2], or a ``w_init`` of the wrong shape.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> X = np.random.default_rng(0).random((1000, 8), dtype=np.float32)
    >>> S = mojolearn.FastICA(n_components=3, random_state=0).fit_transform(X)
    """
    # One native call per public method; its owner runs the whole lifecycle
    # (bindings/decomp_public_lifecycle_unpack.mojo), so `_mode` installs no wrappers.
    _mojolearn_native_public = True

    _parameters = ("n_components", "algorithm", "whiten", "fun", "fun_args", "max_iter", "tol", "w_init",
                   "whiten_solver", "random_state", "numeric_mode", "device")
    _device_door = "decomp"
    #: The member ABI mark (family 32 XDecomp, kind 7; core/xdecomp_member.mojo).
    _mojolearn_member = (32, 7)

    def __init__(self, n_components=None, *, algorithm="parallel", whiten="unit-variance", fun="logcosh",
                 fun_args=None, max_iter=200, tol=1e-4, w_init=None, whiten_solver="svd", random_state=None,
                 numeric_mode=None, device=None):
        if device is not None:
            self._device_set(device)
        self.n_components, self.algorithm, self.whiten, self.fun = n_components, algorithm, whiten, fun
        self.fun_args, self.max_iter, self.tol, self.w_init = fun_args, max_iter, tol, w_init
        self.whiten_solver, self.random_state, self.numeric_mode = whiten_solver, random_state, numeric_mode
        self.device = device

    def fit_transform(self, X, y=None):
        """Fit the model and return the estimated sources.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        y : ignored

        Returns
        -------
        ndarray of shape (n_samples, n_components), float32
        """
        return _DECOMP_CALL(self, "fit_transform", (X,), _DECOMP_CONTEXT)

    def fit(self, X, y=None):
        """Fit the model.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        y : ignored

        Returns
        -------
        self
        """
        return _DECOMP_CALL(self, "fit", (X,), _DECOMP_CONTEXT)

    #: Output names `fastica0`, ..., scikit-learn's (bindings/feature_names_pack.mojo); with it the class has
    #: `set_output`.
    get_feature_names_out = names_rule(PREFIXED, "components_", 0)

    def transform(self, X, copy=True):
        """Recover the sources from X.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        copy : bool, default True
            Accepted for scikit-learn compatibility; X is never modified.

        Returns
        -------
        ndarray of shape (n_samples, n_components), float32
        """
        return _DECOMP_CALL(self, "transform", (X,), _DECOMP_CONTEXT)

    def inverse_transform(self, X, copy=True):
        """Map sources back to the feature space with ``mixing_``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_components)
        copy : bool, default True
            Accepted for scikit-learn compatibility; X is never modified.

        Returns
        -------
        ndarray of shape (n_samples, n_features), float32
        """
        return _DECOMP_CALL(self, "inverse_transform", (X,), _DECOMP_CONTEXT)


# ================================================================ FactorAnalysis
# Every public FactorAnalysis operation is one call into the compiled owner
# (bindings/fa_native_unpack.mojo, driver x_decomp/fa_owner.mojo).
# Reference: scikit-learn `decomposition/_factor_analysis.py`: `fit`,
# `transform`, `get_covariance`, `get_precision`, `score_samples`,
# `_ortho_rotation`. Each iteration's SVD of the scaled data is the QR +
# one-sided Jacobi SVD of decomposition/ (the eigh of the d x d Gram when
# n < d). svd_method='randomized' takes the same exact route (sklearn's
# randomized SVD is an approximation of it).
class FactorAnalysis(_DeviceDoor, _Base):
    """Factor analysis: a linear Gaussian latent variable model.

    Follows scikit-learn's ``FactorAnalysis``, fitted by EM. Both
    ``svd_method`` values use an exact SVD at every iteration (scikit-learn's
    ``"randomized"`` is an approximation of it), so ``iterated_power`` and
    ``random_state`` have no effect.

    Parameters
    ----------
    n_components : int or None, default None
        Dimension of the latent space; None uses ``n_features``.
    tol : float, default 1e-2
        Stop when the log-likelihood gain falls below this.
    copy : bool, default True
        Accepted for scikit-learn compatibility; X is never modified.
    max_iter : int, default 1000
        Maximum number of EM iterations.
    noise_variance_init : array-like of shape (n_features,) or None, default None
        Starting noise variances; None uses ones.
    svd_method : {"lapack", "randomized"}, default "randomized"
        Accepted for scikit-learn compatibility; both run the exact SVD.
    iterated_power : int, default 3
        Accepted for scikit-learn compatibility; unused.
    rotation : {"varimax", "quartimax"} or None, default None
        Rotation applied to the fitted components.
    random_state : int or None, default 0
        Accepted for scikit-learn compatibility; unused.
    numeric_mode : {"identical", "fast"} or None, default None
        Numeric mode for this estimator. None uses the package default
        (``"identical"`` unless changed). In ``identical`` mode, Mojolearn returns
        the same bits on Apple, NVIDIA and AMD GPUs.

    Attributes
    ----------
    components_ : ndarray of shape (n_components, n_features)
        Factor loadings.
    noise_variance_ : ndarray of shape (n_features,)
    mean_ : ndarray of shape (n_features,)
    loglike_ : list of float
        Log-likelihood at each iteration.
    n_iter_ : int
    fit_loop_ : tuple of (int, float)
        The number of iterations the last fit ran (EM iterations, ``n_iter_``) and the time in
        milliseconds its iteration loop took, from the start of the first
        iteration to the end of the last.
    n_features_in_ : int

    Raises
    ------
    ValueError
        For an unsupported ``svd_method`` or ``rotation``, or a
        ``noise_variance_init`` of the wrong length.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> X = np.random.default_rng(0).random((1000, 8), dtype=np.float32)
    >>> fa = mojolearn.FactorAnalysis(n_components=2).fit(X)
    >>> Z = fa.transform(X)
    """
    # One native call per public method; its owner runs the whole lifecycle
    # (bindings/decomp_public_lifecycle_unpack.mojo), so `_mode` installs no wrappers.
    _mojolearn_native_public = True

    _parameters = ("n_components", "tol", "copy", "max_iter", "noise_variance_init", "svd_method",
                   "iterated_power", "rotation", "random_state", "numeric_mode", "device")
    _device_door = "decomp"
    #: The member ABI mark (family 32 XDecomp, kind 8; core/xdecomp_member.mojo).
    _mojolearn_member = (32, 8)

    def __init__(self, n_components=None, *, tol=1e-2, copy=True, max_iter=1000, noise_variance_init=None,
                 svd_method="randomized", iterated_power=3, rotation=None, random_state=0, numeric_mode=None,
                 device=None):
        if device is not None:
            self._device_set(device)
        self.n_components, self.tol, self.copy, self.max_iter = n_components, tol, copy, max_iter
        self.noise_variance_init, self.svd_method, self.iterated_power = noise_variance_init, svd_method, iterated_power
        self.rotation, self.random_state, self.numeric_mode = rotation, random_state, numeric_mode
        self.device = device

    def fit(self, X, y=None):
        """Fit the model with EM.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        y : ignored

        Returns
        -------
        self
        """
        return _DECOMP_CALL(self, "fit", (X,), _DECOMP_CONTEXT)

    #: Output names `factoranalysis0`, ..., scikit-learn's (bindings/feature_names_pack.mojo); with it the
    #: class has `set_output`.
    get_feature_names_out = names_rule(PREFIXED, "components_", 0)

    def transform(self, X):
        """Return the expected latent variables for each sample.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)

        Returns
        -------
        ndarray of shape (n_samples, n_components), float32
        """
        return _DECOMP_CALL(self, "transform", (X,), _DECOMP_CONTEXT)

    # The same one native call as _RandomProjection.fit_transform.
    fit_transform = _RandomProjection.fit_transform

    def get_covariance(self):
        """Return the model covariance ``components_.T @ components_ + diag(noise_variance_)``.

        Returns
        -------
        ndarray of shape (n_features, n_features), float32
        """
        return _DECOMP_CALL(self, "get_covariance", (), _DECOMP_CONTEXT)

    def get_precision(self):
        """Return the inverse of the model covariance.

        Returns
        -------
        ndarray of shape (n_features, n_features), float32

        Raises
        ------
        ValueError
            If the covariance is singular.
        """
        return _DECOMP_CALL(self, "get_precision", (), _DECOMP_CONTEXT)

    def score_samples(self, X):
        """Return the log-likelihood of each sample under the model.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)

        Returns
        -------
        ndarray of shape (n_samples,), float32
        """
        return _DECOMP_CALL(self, "score_samples", (X,), _DECOMP_CONTEXT)

    def score(self, X, y=None):
        """Return the average log-likelihood of the samples.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        y : ignored

        Returns
        -------
        float
        """
        return _DECOMP_CALL(self, "score", (X,), _DECOMP_CONTEXT)


# ================================================================ LatentDirichletAllocation


# Reference: scikit-learn `decomposition/_lda.py` with
# `_online_lda_fast.pyx`: `_init_latent_vars`, `_e_step`,
# `_update_doc_distribution`, `_em_step`, `_approx_bound`, `transform`,
# `perplexity`, `score`. Variational EM in a fixed order: every document's
# inner loop is one thread, the sufficient statistics one gemm. The
# Gamma(100, 1/100) draws are Marsaglia-Tsang on the Philox stream. Online
# mini-batches go in row order, as sklearn with no shuffle does. A
# scipy.sparse count matrix is densified (exact); the per-document cell
# already skips zero counts.
class LatentDirichletAllocation(_DeviceDoor, _Base):
    """Latent Dirichlet allocation topic model, fitted by variational EM.

    Follows scikit-learn's ``LatentDirichletAllocation``. X is a
    document-term count matrix (non-negative; a ``scipy.sparse`` matrix is
    densified). Random draws come from mojolearn's own generator, so topics
    differ from scikit-learn's for the same seed. Online learning takes the
    mini-batches in row order.

    Parameters
    ----------
    n_components : int, default 10
        Number of topics.
    doc_topic_prior : float or None, default None
        Prior on the document-topic distribution; None uses
        ``1 / n_components``.
    topic_word_prior : float or None, default None
        Prior on the topic-word distribution; None uses ``1 / n_components``.
    learning_method : {"batch", "online"}, default "batch"
        Use all data in each update, or mini-batches.
    learning_decay : float, default 0.7
        Online learning rate decay.
    learning_offset : float, default 10.0
        Online learning rate offset (down-weights early iterations).
    max_iter : int, default 10
        Maximum passes over the data.
    batch_size : int, default 128
        Documents per mini-batch for online learning; must be a positive int.
    evaluate_every : int, default -1
        Compute perplexity every this many iterations and stop once it
        improves by less than ``perp_tol``; 0 or negative never evaluates.
    total_samples : float, default 1e6
        Total number of documents, used by ``partial_fit`` and
        ``perplexity(sub_sampling=True)``.
    perp_tol : float, default 0.1
        Perplexity tolerance for ``evaluate_every``.
    mean_change_tol : float, default 1e-3
        Stopping tolerance of the per-document E-step.
    max_doc_update_iter : int, default 100
        Maximum E-step iterations per document.
    n_jobs : ignored
    verbose : ignored
    random_state : int or None, default None
        Seed; None means 0.
    numeric_mode : {"identical", "fast"} or None, default None
        Numeric mode for this estimator. None uses the package default
        (``"identical"`` unless changed). In ``identical`` mode, Mojolearn returns
        the same bits on Apple, NVIDIA and AMD GPUs.

    Attributes
    ----------
    components_ : ndarray of shape (n_components, n_features)
        Variational topic-word parameters.
    exp_dirichlet_component_ : ndarray of shape (n_components, n_features)
    doc_topic_prior_ : float
    topic_word_prior_ : float
    bound_ : float
        Final perplexity on the training data.
    n_iter_ : int
    n_batch_iter_ : int
    n_features_in_ : int

    Raises
    ------
    ValueError
        If X has negative values, or ``learning_method`` or ``batch_size``
        is invalid.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> X = np.random.default_rng(0).integers(0, 5, (200, 30)).astype(np.float32)
    >>> lda = mojolearn.LatentDirichletAllocation(n_components=4, random_state=0).fit(X)
    >>> doc_topics = lda.transform(X)
    """
    # One native call per public method; its owner runs the whole lifecycle
    # (bindings/decomp_public_lifecycle_unpack.mojo), so `_mode` installs no wrappers.
    _mojolearn_native_public = True

    # scikit-learn tags, read by `_mode.sklearn_tags`
    _sklearn_input_tags = {"positive_only": True}
    _parameters = ("n_components", "doc_topic_prior", "topic_word_prior", "learning_method", "learning_decay",
                   "learning_offset", "max_iter", "batch_size", "evaluate_every", "total_samples", "perp_tol",
                   "mean_change_tol", "max_doc_update_iter", "random_state", "numeric_mode",
                   "n_jobs", "verbose", "device")
    _device_door = "decomp"

    #: The member ABI mark (family 32 XDecomp, kind 15; core/xdecomp_member.mojo).
    _mojolearn_member = (32, 15)

    def __init__(self, n_components=10, *, doc_topic_prior=None, topic_word_prior=None, learning_method="batch",
                 learning_decay=0.7, learning_offset=10.0, max_iter=10, batch_size=128, evaluate_every=-1,
                 total_samples=1e6, perp_tol=1e-1, mean_change_tol=1e-3, max_doc_update_iter=100, n_jobs=None,
                 verbose=0, random_state=None, numeric_mode=None, device=None):
        if device is not None:
            self._device_set(device)
        self.n_components, self.doc_topic_prior, self.topic_word_prior = n_components, doc_topic_prior, topic_word_prior
        self.learning_method, self.learning_decay, self.learning_offset = learning_method, learning_decay, learning_offset
        self.max_iter, self.batch_size, self.evaluate_every = max_iter, batch_size, evaluate_every
        self.total_samples, self.perp_tol, self.mean_change_tol = total_samples, perp_tol, mean_change_tol
        self.max_doc_update_iter, self.n_jobs, self.verbose = max_doc_update_iter, n_jobs, verbose
        self.random_state, self.numeric_mode = random_state, numeric_mode
        self.device = device

    def fit(self, X, y=None):
        """Fit the topic model to a document-term matrix.

        Parameters
        ----------
        X : array-like or scipy.sparse matrix of shape (n_samples, n_features)
            Non-negative word counts.
        y : ignored

        Returns
        -------
        self
        """
        return _DECOMP_CALL(self, "fit", (X,), _DECOMP_CONTEXT)

    def partial_fit(self, X, y=None):
        """Update the model with one batch of documents (online learning).

        Parameters
        ----------
        X : array-like or scipy.sparse matrix of shape (n_samples, n_features)
            Non-negative word counts, split into mini-batches of
            ``batch_size``.
        y : ignored

        Returns
        -------
        self
        """
        return _DECOMP_CALL(self, "partial_fit", (X,), _DECOMP_CONTEXT)

    #: Output names `latentdirichletallocation0`, ..., scikit-learn's (bindings/feature_names_pack.mojo);
    #: with it the class has `set_output`.
    get_feature_names_out = names_rule(PREFIXED, "components_", 0)

    def transform(self, X, *, normalize=True):
        """Return the topic distribution of each document.

        Parameters
        ----------
        X : array-like or scipy.sparse matrix of shape (n_samples, n_features)
            Non-negative word counts.
        normalize : bool, default True
            Normalize each row to sum to 1.

        Returns
        -------
        ndarray of shape (n_samples, n_components), float32
        """
        return _DECOMP_CALL(self, "transform", (X, normalize), _DECOMP_CONTEXT)

    def fit_transform(self, X, y=None, *, normalize=True):
        """Fit the model, then return ``transform(X, normalize=normalize)``.

        Parameters
        ----------
        X : array-like or scipy.sparse matrix of shape (n_samples, n_features)
        y : ignored
        normalize : bool, default True

        Returns
        -------
        ndarray of shape (n_samples, n_components), float32
        """
        return _DECOMP_CALL(self, "fit_transform", (X, normalize), _DECOMP_CONTEXT)

    def score(self, X, y=None):
        """Return the approximate log-likelihood (variational bound) of X.

        Parameters
        ----------
        X : array-like or scipy.sparse matrix of shape (n_samples, n_features)
        y : ignored

        Returns
        -------
        float
        """
        return _DECOMP_CALL(self, "score", (X,), _DECOMP_CONTEXT)

    def perplexity(self, X, sub_sampling=False):
        """Return the approximate perplexity of X.

        Parameters
        ----------
        X : array-like or scipy.sparse matrix of shape (n_samples, n_features)
        sub_sampling : bool, default False
            Scale the bound as if X were a sample of ``total_samples``
            documents.

        Returns
        -------
        float
            Infinity when X has no words.
        """
        return _DECOMP_CALL(self, "perplexity", (X, sub_sampling), _DECOMP_CONTEXT)


# The compiled owner of the decomposition estimators whose public operations
# are one native call each (bindings/decomp_native_door.mojo): FastICA, ...
from . import _native_decomp_bridge  # noqa: E402
_DECOMP_CALL, _DECOMP_CONTEXT = _native_decomp_bridge.connect_public({
    "FastICA": FastICA, "NMF": NMF, "FactorAnalysis": FactorAnalysis,
    "LatentDirichletAllocation": LatentDirichletAllocation,
    "GaussianRandomProjection": GaussianRandomProjection, "SparseRandomProjection": SparseRandomProjection})
# glue: these classes' `device=` door (`_decomp_common._DEVICE_DOORS`), once at import
_DEVICE_DOORS["decomp"] = (_DECOMP_CALL, _DECOMP_CONTEXT)
