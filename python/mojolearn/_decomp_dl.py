# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""DictionaryLearning, MiniBatchDictionaryLearning, SparsePCA, MiniBatchSparsePCA, SparseCoder,
sparse_encode and the import-time connection of their native owner (bindings/dict_learning_native_unpack.mojo),
with the x_decomp tables the manifold members read from the shared family context.

Moved whole out of `_expansion_decomp.py` (lane py-algo-b3, 2026-11-28); `_expansion_decomp` and
`mojolearn.<name>` still name these.
"""
from . import _native_family_bridge
from ._decomp_common import _Base, _DeviceDoor, _DEVICE_DOORS
from ._feature_names import names_rule, PREFIXED

__all__ = ["DictionaryLearning", "MiniBatchDictionaryLearning", "SparsePCA", "MiniBatchSparsePCA",
           "sparse_encode", "SparseCoder"]


# ================================================================ dictionary learning / sparse PCA
def sparse_encode(X, dictionary, *, algorithm="lasso_lars", n_nonzero_coefs=None, alpha=None, init=None,
                  max_iter=1000, positive=False, numeric_mode=None, device=None, **_ignored):
    """Sparse-code each row of X against a fixed dictionary.

    Follows scikit-learn's ``sparse_encode``. ``"lasso_lars"`` and
    ``"lasso_cd"`` solve the same Lasso problem (both by coordinate descent;
    the optimum does not depend on the path). Other scikit-learn keywords
    (such as ``n_jobs`` or ``check_input``) are accepted and ignored.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
    dictionary : array-like of shape (n_components, n_features)
        Dictionary atoms, one per row.
    algorithm : {"lasso_lars", "lasso_cd", "lars", "omp", "threshold"}, default "lasso_lars"
        Coding method.
    n_nonzero_coefs : int or None, default None
        Nonzero coefficients per row for ``"lars"`` and ``"omp"``. None uses
        ``min(max(n_features / 10, 1), n_components)``.
    alpha : float or None, default None
        Penalty for the Lasso methods, or threshold for ``"threshold"``.
        None uses 1.0.
    init : array-like of shape (n_samples, n_components) or None, default None
        Starting code for ``"lasso_cd"``.
    max_iter : int, default 1000
        Maximum iterations for the Lasso methods.
    positive : bool, default False
        Force the code to be non-negative (Lasso methods and ``"threshold"``).
    numeric_mode : {"identical", "fast"} or None, default None
        Numeric mode for this call. None uses the package default
        (``"identical"`` unless changed). In ``identical`` mode, Mojolearn returns
        the same bits on Apple, NVIDIA and AMD GPUs.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device, 'cpu' runs on
        the CPU and 'gpu' requires a GPU installation. Other values raise ValueError.

    Returns
    -------
    ndarray of shape (n_samples, n_components), float32

    Raises
    ------
    ValueError
        For an unknown ``algorithm``.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> D = rng.random((5, 8), dtype=np.float32)
    >>> code = mojolearn.sparse_encode(rng.random((100, 8), dtype=np.float32), D, algorithm="omp", n_nonzero_coefs=2)
    """
    return _DL_CALL(None, "sparse_encode", (X, dictionary, algorithm, n_nonzero_coefs, alpha, init, max_iter,
                                            positive, numeric_mode, device), _DL_CONTEXT)


class _SparseCoding(_DeviceDoor, _Base):
    # One native call per public method; its owner runs the whole lifecycle
    # (bindings/decomp_public_lifecycle_unpack.mojo), so `_mode` installs no wrappers.
    _device_door = "dl"

    _mojolearn_native_public = True

    def transform(self, X):
        """Encode X as a sparse combination of the dictionary atoms.

        Uses ``transform_algorithm`` and its settings.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)

        Returns
        -------
        ndarray of shape (n_samples, n_components), float32
            Twice as many columns when ``split_sign=True``.
        """
        return _DL_CALL(self, "coding_transform", (X,), _DL_CONTEXT)

    def inverse_transform(self, X):
        """Rebuild data from a code: ``code @ components_``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_components)
            A code, as returned by ``transform`` (with ``2 * n_components``
            columns when ``split_sign=True``).

        Returns
        -------
        ndarray of shape (n_samples, n_features), float32
        """
        return _DL_CALL(self, "coding_inverse", (X,), _DL_CONTEXT)


# Reference: scikit-learn `decomposition/_dict_learning.py`:
# `_dict_learning`, `_update_dict`, `_sparse_encode_precomputed`,
# `_BaseSparseCoding._transform`. The initial SVD is exact (QR + one-sided
# Jacobi); a resampled unused atom is drawn from the Philox stream.
# fit_algorithm 'lars' solves its Lasso by coordinate descent (the same
# optimum). callback is refused by name.
class DictionaryLearning(_SparseCoding):
    """Learn a dictionary in which the data has a sparse representation.

    Follows scikit-learn's ``DictionaryLearning``: alternates sparse coding
    of X with updates of the dictionary atoms. The starting dictionary comes
    from an exact SVD of X, and both ``fit_algorithm`` values solve the same
    Lasso problem by coordinate descent.

    Parameters
    ----------
    n_components : int or None, default None
        Number of atoms; None uses ``n_features``.
    alpha : float, default 1
        Sparsity penalty used while fitting.
    max_iter : int, default 1000
        Maximum number of iterations.
    tol : float, default 1e-8
        Convergence tolerance.
    fit_algorithm : {"lars", "cd"}, default "lars"
        Lasso solver name used while fitting (both give the same optimum).
    transform_algorithm : {"omp", "lasso_lars", "lasso_cd", "lars", "threshold"}, default "omp"
        Method used by ``transform``; see :func:`sparse_encode`.
    transform_n_nonzero_coefs : int or None, default None
        Nonzero coefficients for ``"omp"`` and ``"lars"`` in ``transform``.
    transform_alpha : float or None, default None
        Penalty or threshold used by ``transform``; None uses ``alpha``.
    n_jobs : ignored
    code_init : array-like of shape (n_samples, n_components) or None, default None
        Starting code; used only together with ``dict_init``.
    dict_init : array-like of shape (n_components, n_features) or None, default None
        Starting dictionary; used only together with ``code_init``.
    callback : None
        Must be None; a callable raises NotImplementedError.
    verbose : ignored
    split_sign : bool, default False
        Return the positive and negative parts of the code as separate
        columns.
    random_state : int or None, default None
        Seed used to resample unused atoms; None means 0.
    positive_code : bool, default False
        Force the code to be non-negative.
    positive_dict : bool, default False
        Force the dictionary to be non-negative.
    transform_max_iter : int, default 1000
        Maximum iterations of the Lasso methods during fit and transform.
    numeric_mode : {"identical", "fast"} or None, default None
        Numeric mode for this estimator. None uses the package default
        (``"identical"`` unless changed). In ``identical`` mode, Mojolearn returns
        the same bits on Apple, NVIDIA and AMD GPUs.

    Attributes
    ----------
    components_ : ndarray of shape (n_components, n_features)
        The dictionary atoms.
    error_ : list of float
        Objective value at each iteration.
    n_iter_ : int
    n_features_in_ : int

    Raises
    ------
    ValueError
        For an unknown ``fit_algorithm`` or ``transform_algorithm``.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> X = np.random.default_rng(0).random((500, 8), dtype=np.float32)
    >>> dl = mojolearn.DictionaryLearning(n_components=5, max_iter=20, random_state=0)
    >>> code = dl.fit_transform(X)
    """
    _parameters = ("n_components", "alpha", "max_iter", "tol", "fit_algorithm", "transform_algorithm",
                   "transform_n_nonzero_coefs", "transform_alpha", "split_sign", "random_state",
                   "positive_code", "positive_dict", "transform_max_iter", "numeric_mode",
                   "callback", "code_init", "dict_init", "n_jobs", "verbose", "device")

    #: The member ABI mark (family 32 XDecomp, kind 9; core/xdecomp_member.mojo).
    _mojolearn_member = (32, 9)

    #: Output names `dictionarylearning0`, ..., scikit-learn's (bindings/feature_names_pack.mojo); with it
    #: the class has `set_output`.
    get_feature_names_out = names_rule(PREFIXED, "components_", 0)

    def __init__(self, n_components=None, *, alpha=1, max_iter=1000, tol=1e-8, fit_algorithm="lars",
                 transform_algorithm="omp", transform_n_nonzero_coefs=None, transform_alpha=None, n_jobs=None,
                 code_init=None, dict_init=None, callback=None, verbose=False, split_sign=False, random_state=None,
                 positive_code=False, positive_dict=False, transform_max_iter=1000, numeric_mode=None, device=None):
        if device is not None:
            self._device_set(device)
        self.n_components, self.alpha, self.max_iter, self.tol = n_components, alpha, max_iter, tol
        self.fit_algorithm, self.transform_algorithm = fit_algorithm, transform_algorithm
        self.transform_n_nonzero_coefs, self.transform_alpha = transform_n_nonzero_coefs, transform_alpha
        self.n_jobs, self.code_init, self.dict_init, self.callback = n_jobs, code_init, dict_init, callback
        self.verbose, self.split_sign, self.random_state = verbose, split_sign, random_state
        self.positive_code, self.positive_dict = positive_code, positive_dict
        self.transform_max_iter, self.numeric_mode = transform_max_iter, numeric_mode
        self.device = device

    def fit(self, X, y=None):
        """Fit the dictionary to X.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        y : ignored

        Returns
        -------
        self
        """
        return _DL_CALL(self, "dl_fit", (X,), _DL_CONTEXT)

    def fit_transform(self, X, y=None):
        """Fit the dictionary and return the code found while fitting.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        y : ignored

        Returns
        -------
        ndarray of shape (n_samples, n_components), float32
            Twice as many columns when ``split_sign=True``.
        """
        return _DL_CALL(self, "dl_fit_transform", (X,), _DL_CONTEXT)


# Reference: `_dict_learning.py::MiniBatchDictionaryLearning`:
# `_initialize_dict`, `_minibatch_step`, `_update_inner_stats`,
# `_check_convergence`. The shuffle is a Philox permutation (sort of
# counter draws, ties to the lower index) and the initial dictionary the
# exact SVD (sklearn: randomized).
class MiniBatchDictionaryLearning(_SparseCoding):
    """Learn a sparse-coding dictionary from mini-batches.

    Follows scikit-learn's ``MiniBatchDictionaryLearning``. The starting
    dictionary comes from an exact SVD (scikit-learn uses a randomized one)
    and the shuffle uses mojolearn's own generator, so results differ
    slightly from scikit-learn's for the same seed.

    Parameters
    ----------
    n_components : int or None, default None
        Number of atoms; None uses ``n_features``.
    alpha : float, default 1
        Sparsity penalty used while fitting.
    max_iter : int, default 1000
        Maximum passes over the data.
    fit_algorithm : {"lars", "cd"}, default "lars"
        Lasso solver name used while fitting.
    n_jobs : ignored
    batch_size : int, default 256
        Rows per mini-batch (capped at ``n_samples``).
    shuffle : bool, default True
        Shuffle the rows once before fitting.
    dict_init : array-like of shape (n_components, n_features) or None, default None
        Starting dictionary.
    transform_algorithm : {"omp", "lasso_lars", "lasso_cd", "lars", "threshold"}, default "omp"
        Method used by ``transform``; see :func:`sparse_encode`.
    transform_n_nonzero_coefs : int or None, default None
        Nonzero coefficients for ``"omp"`` and ``"lars"`` in ``transform``.
    transform_alpha : float or None, default None
        Penalty or threshold used by ``transform``; None uses ``alpha``.
    verbose : ignored
    split_sign : bool, default False
        Return the positive and negative parts of the code as separate
        columns.
    random_state : int or None, default None
        Seed for the shuffle; None means 0.
    positive_code : bool, default False
        Force the code to be non-negative.
    positive_dict : bool, default False
        Force the dictionary to be non-negative.
    transform_max_iter : int, default 1000
        Maximum iterations of the Lasso methods during fit and transform.
    callback : None
        Must be None; a callable raises NotImplementedError.
    tol : float, default 1e-3
        Stop when the dictionary changes less than this between steps.
    max_no_improvement : int or None, default 10
        Stop after this many mini-batches without improvement of the
        smoothed cost; None disables this test.
    numeric_mode : {"identical", "fast"} or None, default None
        Numeric mode for this estimator. None uses the package default
        (``"identical"`` unless changed). In ``identical`` mode, Mojolearn returns
        the same bits on Apple, NVIDIA and AMD GPUs.

    Attributes
    ----------
    components_ : ndarray of shape (n_components, n_features)
        The dictionary atoms.
    n_iter_ : int
        Passes over the data.
    n_steps_ : int
        Mini-batches processed.
    n_features_in_ : int

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> X = np.random.default_rng(0).random((1000, 8), dtype=np.float32)
    >>> dl = mojolearn.MiniBatchDictionaryLearning(n_components=5, max_iter=5, random_state=0).fit(X)
    >>> code = dl.transform(X)
    """
    _parameters = ("n_components", "alpha", "max_iter", "fit_algorithm", "batch_size", "shuffle",
                   "transform_algorithm", "transform_n_nonzero_coefs", "transform_alpha", "split_sign",
                   "random_state", "positive_code", "positive_dict", "transform_max_iter", "tol",
                   "max_no_improvement", "numeric_mode",
                   "callback", "dict_init", "n_jobs", "verbose", "device")

    #: The member ABI mark (family 32 XDecomp, kind 10; core/xdecomp_member.mojo).
    _mojolearn_member = (32, 10)

    #: Output names `minibatchdictionarylearning0`, ..., scikit-learn's (bindings/feature_names_pack.mojo);
    #: with it the class has `set_output`.
    get_feature_names_out = names_rule(PREFIXED, "components_", 0)

    def __init__(self, n_components=None, *, alpha=1, max_iter=1000, fit_algorithm="lars", n_jobs=None,
                 batch_size=256, shuffle=True, dict_init=None, transform_algorithm="omp",
                 transform_n_nonzero_coefs=None, transform_alpha=None, verbose=False, split_sign=False,
                 random_state=None, positive_code=False, positive_dict=False, transform_max_iter=1000,
                 callback=None, tol=1e-3, max_no_improvement=10, numeric_mode=None, device=None):
        if device is not None:
            self._device_set(device)
        self.n_components, self.alpha, self.max_iter, self.fit_algorithm = n_components, alpha, max_iter, fit_algorithm
        self.n_jobs, self.batch_size, self.shuffle, self.dict_init = n_jobs, batch_size, shuffle, dict_init
        self.transform_algorithm, self.transform_n_nonzero_coefs = transform_algorithm, transform_n_nonzero_coefs
        self.transform_alpha, self.verbose, self.split_sign = transform_alpha, verbose, split_sign
        self.random_state, self.positive_code, self.positive_dict = random_state, positive_code, positive_dict
        self.transform_max_iter, self.callback, self.tol = transform_max_iter, callback, tol
        self.max_no_improvement, self.numeric_mode = max_no_improvement, numeric_mode
        self.device = device

    def fit(self, X, y=None):
        """Fit the dictionary to X.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        y : ignored

        Returns
        -------
        self
        """
        return _DL_CALL(self, "mbdl_fit", (X,), _DL_CONTEXT)

    def fit_transform(self, X, y=None):
        """Fit the dictionary, then return ``transform(X)``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        y : ignored

        Returns
        -------
        ndarray of shape (n_samples, n_components), float32
        """
        return _DL_CALL(self, "mbdl_fit_transform", (X,), _DL_CONTEXT)


class _BaseSparsePCA(_DeviceDoor, _Base):
    # One native call per public method; its owner runs the whole lifecycle
    # (bindings/decomp_public_lifecycle_unpack.mojo), so `_mode` installs no wrappers.
    _device_door = "dl"

    _mojolearn_native_public = True

    # fit is one call into the same owner, for both subclasses.
    def fit(self, X, y=None):
        """Fit the sparse components.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        y : ignored

        Returns
        -------
        self
        """
        return _DL_CALL(self, "spca_fit", (X,), _DL_CONTEXT)

    # fit, fit_transform, transform and inverse_transform are one call each
    # into the native dictionary-learning owner (bindings/dict_learning_native_unpack.mojo),
    # which tells SparsePCA and MiniBatchSparsePCA apart by class.
    def fit_transform(self, X, y=None):
        """Fit the sparse components, then return ``transform(X)``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        y : ignored

        Returns
        -------
        ndarray of shape (n_samples, n_components), float32
        """
        return _DL_CALL(self, "spca_fit_transform", (X,), _DL_CONTEXT)

    #: Output names `<class name lowercased><i>`, scikit-learn's (bindings/feature_names_pack.mojo); with it
    #: both sparse PCAs have `set_output`.
    get_feature_names_out = names_rule(PREFIXED, "components_", 0)

    # sklearn `_BaseSparsePCA.transform`: ridge_regression(components_.T,
    # (X - mean_).T, ridge_alpha, solver='cholesky').
    def transform(self, X):
        """Project X onto the sparse components by ridge regression.

        Solves a least-squares problem with penalty ``ridge_alpha`` for each
        centered row, as scikit-learn does.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)

        Returns
        -------
        ndarray of shape (n_samples, n_components), float32
        """
        return _DL_CALL(self, "spca_transform", (X,), _DL_CONTEXT)

    def inverse_transform(self, X):
        """Map projected data back: ``X @ components_ + mean_``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_components)

        Returns
        -------
        ndarray of shape (n_samples, n_features), float32
        """
        return _DL_CALL(self, "spca_inverse", (X,), _DL_CONTEXT)


# Reference: scikit-learn `decomposition/_sparse_pca.py`: dictionary
# learning on the centered X^T, the code's transpose the components.
class SparsePCA(_BaseSparsePCA):
    """Sparse principal component analysis.

    Follows scikit-learn's ``SparsePCA``: finds components with few nonzero
    loadings by dictionary learning on the centered, transposed data. Each
    component is scaled to unit norm.

    Parameters
    ----------
    n_components : int or None, default None
        Number of components; None uses ``n_features``.
    alpha : float, default 1
        Sparsity penalty; larger values give sparser components.
    ridge_alpha : float, default 0.01
        Ridge penalty used by ``transform``.
    max_iter : int, default 1000
        Maximum number of iterations.
    tol : float, default 1e-8
        Convergence tolerance.
    method : {"lars", "cd"}, default "lars"
        Lasso solver name (both give the same optimum).
    n_jobs : ignored
    U_init : array-like of shape (n_samples, n_components) or None, default None
        Starting sample loadings; used only together with ``V_init``.
    V_init : array-like of shape (n_components, n_features) or None, default None
        Starting components; used only together with ``U_init``.
    verbose : ignored
    random_state : int or None, default None
        Seed used to resample unused atoms; None means 0.
    numeric_mode : {"identical", "fast"} or None, default None
        Numeric mode for this estimator. None uses the package default
        (``"identical"`` unless changed). In ``identical`` mode, Mojolearn returns
        the same bits on Apple, NVIDIA and AMD GPUs.

    Attributes
    ----------
    components_ : ndarray of shape (n_components, n_features)
        Sparse components, each scaled to unit norm.
    n_components_ : int
    mean_ : ndarray of shape (n_features,)
    n_iter_ : int
    n_features_in_ : int
    error_ : list of float
        Objective value at each iteration.

    Raises
    ------
    ValueError
        If ``method`` is not ``"lars"`` or ``"cd"``.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> X = np.random.default_rng(0).random((500, 8), dtype=np.float32)
    >>> spca = mojolearn.SparsePCA(n_components=3, max_iter=20, random_state=0).fit(X)
    >>> Z = spca.transform(X)
    """
    _parameters = ("n_components", "alpha", "ridge_alpha", "max_iter", "tol", "method", "random_state",
                   "numeric_mode",
                   "U_init", "V_init", "n_jobs", "verbose", "device")

    #: The member ABI mark (family 32 XDecomp, kind 12; core/xdecomp_member.mojo).
    _mojolearn_member = (32, 12)

    def __init__(self, n_components=None, *, alpha=1, ridge_alpha=0.01, max_iter=1000, tol=1e-8, method="lars",
                 n_jobs=None, U_init=None, V_init=None, verbose=False, random_state=None, numeric_mode=None, device=None):
        if device is not None:
            self._device_set(device)
        self.n_components, self.alpha, self.ridge_alpha = n_components, alpha, ridge_alpha
        self.max_iter, self.tol, self.method, self.n_jobs = max_iter, tol, method, n_jobs
        self.U_init, self.V_init, self.verbose, self.random_state = U_init, V_init, verbose, random_state
        self.numeric_mode = numeric_mode
        self.device = device


# MiniBatchDictionaryLearning on the centered X^T, the components its
# lasso_lars transform of X^T. callback is not forwarded (never called).
class MiniBatchSparsePCA(_BaseSparsePCA):
    """Sparse principal component analysis fitted on mini-batches.

    Follows scikit-learn's ``MiniBatchSparsePCA``: runs
    :class:`MiniBatchDictionaryLearning` on the centered, transposed data.
    Each component is scaled to unit norm.

    Parameters
    ----------
    n_components : int or None, default None
        Number of components; None uses ``n_features``.
    alpha : float, default 1
        Sparsity penalty.
    ridge_alpha : float, default 0.01
        Ridge penalty used by ``transform``.
    max_iter : int, default 1000
        Maximum passes over the data.
    callback : ignored
    batch_size : int, default 3
        Features per mini-batch (the data is transposed).
    verbose : ignored
    shuffle : bool, default True
        Shuffle once before fitting.
    n_jobs : ignored
    method : {"lars", "cd"}, default "lars"
        Lasso solver name.
    random_state : int or None, default None
        Seed for the shuffle; None means 0.
    tol : float, default 1e-3
        Convergence tolerance on the dictionary change.
    max_no_improvement : int or None, default 10
        Stop after this many mini-batches without improvement; None disables
        this test.
    numeric_mode : {"identical", "fast"} or None, default None
        Numeric mode for this estimator. None uses the package default
        (``"identical"`` unless changed). In ``identical`` mode, Mojolearn returns
        the same bits on Apple, NVIDIA and AMD GPUs.

    Attributes
    ----------
    components_ : ndarray of shape (n_components, n_features)
        Sparse components, each scaled to unit norm.
    n_components_ : int
    mean_ : ndarray of shape (n_features,)
    n_iter_ : int
    n_features_in_ : int

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> X = np.random.default_rng(0).random((500, 8), dtype=np.float32)
    >>> spca = mojolearn.MiniBatchSparsePCA(n_components=3, max_iter=5, random_state=0).fit(X)
    """
    _parameters = ("n_components", "alpha", "ridge_alpha", "max_iter", "batch_size", "shuffle", "method",
                   "random_state", "tol", "max_no_improvement", "numeric_mode",
                   "callback", "n_jobs", "verbose", "device")

    #: The member ABI mark (family 32 XDecomp, kind 13; core/xdecomp_member.mojo).
    _mojolearn_member = (32, 13)

    def __init__(self, n_components=None, *, alpha=1, ridge_alpha=0.01, max_iter=1000, callback=None,
                 batch_size=3, verbose=False, shuffle=True, n_jobs=None, method="lars", random_state=None,
                 tol=1e-3, max_no_improvement=10, numeric_mode=None, device=None):
        if device is not None:
            self._device_set(device)
        self.n_components, self.alpha, self.ridge_alpha, self.max_iter = n_components, alpha, ridge_alpha, max_iter
        self.callback, self.batch_size, self.verbose, self.shuffle = callback, batch_size, verbose, shuffle
        self.n_jobs, self.method, self.random_state, self.tol = n_jobs, method, random_state, tol
        self.max_no_improvement, self.numeric_mode = max_no_improvement, numeric_mode
        self.device = device


class SparseCoder(_SparseCoding):
    """Sparse coding against a fixed, precomputed dictionary.

    Follows scikit-learn's ``SparseCoder``; ``transform`` encodes each row
    with :func:`sparse_encode`. Nothing is learned, so ``fit`` does nothing.

    Parameters
    ----------
    dictionary : array-like of shape (n_components, n_features)
        Dictionary atoms, one per row.
    transform_algorithm : {"omp", "lasso_lars", "lasso_cd", "lars", "threshold"}, default "omp"
        Coding method. An unknown value raises ValueError at ``fit`` or
        ``transform``.
    transform_n_nonzero_coefs : int or None, default None
        Nonzero coefficients for ``"omp"`` and ``"lars"``.
    transform_alpha : float or None, default None
        Penalty or threshold; None uses 1.0.
    split_sign : bool, default False
        Return the positive and negative parts of the code as separate
        columns.
    n_jobs : ignored
    positive_code : bool, default False
        Force the code to be non-negative.
    transform_max_iter : int, default 1000
        Maximum iterations of the Lasso methods.
    numeric_mode : {"identical", "fast"} or None, default None
        Numeric mode for this estimator. None uses the package default
        (``"identical"`` unless changed). In ``identical`` mode, Mojolearn returns
        the same bits on Apple, NVIDIA and AMD GPUs.

    Attributes
    ----------
    components_ : ndarray of shape (n_components, n_features)
    n_components_ : int
    n_features_in_ : int

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> coder = mojolearn.SparseCoder(rng.random((5, 8), dtype=np.float32), transform_n_nonzero_coefs=2)
    >>> code = coder.transform(rng.random((100, 8), dtype=np.float32))
    """
    # stateless: the dictionary is a constructor parameter, so transform needs no fit
    _sklearn_requires_fit = False
    _parameters = ("dictionary", "transform_algorithm", "transform_n_nonzero_coefs", "transform_alpha",
                   "split_sign", "positive_code", "transform_max_iter", "numeric_mode",
                   "n_jobs", "device")

    #: The member ABI mark (family 32 XDecomp, kind 11; core/xdecomp_member.mojo).
    _mojolearn_member = (32, 11)

    #: Output names `sparsecoder0`, ..., one per dictionary atom, scikit-learn's
    #: (bindings/feature_names_pack.mojo; no fit needed, as for transform); with it the class has `set_output`.
    get_feature_names_out = names_rule(PREFIXED, "dictionary", 0)

    def __init__(self, dictionary, *, transform_algorithm="omp", transform_n_nonzero_coefs=None, transform_alpha=None,
                 split_sign=False, n_jobs=None, positive_code=False, transform_max_iter=1000, numeric_mode=None, device=None):
        if device is not None:
            self._device_set(device)
        self.dictionary, self.transform_algorithm = dictionary, transform_algorithm
        self.transform_n_nonzero_coefs, self.transform_alpha = transform_n_nonzero_coefs, transform_alpha
        self.split_sign, self.n_jobs, self.positive_code = split_sign, n_jobs, positive_code
        self.transform_max_iter, self.numeric_mode = transform_max_iter, numeric_mode
        self.device = device

    # Nothing is learned: `transform` works without `fit` (scikit-learn tags
    # SparseCoder requires_fit=False). `__init__` stores the parameters
    # verbatim; every operation checks them and reads the dictionary, in
    # the native dictionary-learning owner.
    def transform(self, X):
        """Encode X as a sparse combination of the dictionary atoms.

        Uses ``transform_algorithm`` and its settings.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)

        Returns
        -------
        ndarray of shape (n_samples, n_components), float32
            Twice as many columns when ``split_sign=True``.
        """
        return _DL_CALL(self, "coder_transform", (X,), _DL_CONTEXT)

    def inverse_transform(self, X):
        """Rebuild data from a code: ``code @ dictionary``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_components)
            A code, as returned by ``transform`` (with ``2 * n_components``
            columns when ``split_sign=True``).

        Returns
        -------
        ndarray of shape (n_samples, n_features), float32
        """
        return _DL_CALL(self, "coder_inverse", (X,), _DL_CONTEXT)

    def fit(self, X, y=None):
        """Check the parameters, record the dictionary's shape and return self
        (the dictionary is fixed; nothing is learned).

        Returns
        -------
        self
        """
        return _DL_CALL(self, "coder_fit", (X,), _DL_CONTEXT)

    def fit_transform(self, X, y=None):
        """Return ``transform(X)``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        y : ignored

        Returns
        -------
        ndarray of shape (n_samples, n_components), float32
        """
        return _DL_CALL(self, "coder_fit_transform", (X,), _DL_CONTEXT)


# The native dictionary-learning owner (bindings/dict_learning_native_unpack.mojo):
# DictionaryLearning, MiniBatchDictionaryLearning, SparseCoder, SparsePCA,
# MiniBatchSparsePCA and sparse_encode, one call per public operation.
from ._native_decomp_kit_bridge import connect_public as _connect_decomp_kit  # noqa: E402
_DL_CALL, _DL_CONTEXT = _connect_decomp_kit("dict_learning_native_call", minibatch_sparse_pca_class=MiniBatchSparsePCA)
# glue: the manifold members (Isomap, LLE, MDS: core/xdecomp_member.mojo kinds 16-18) resolve their route through
# the x_decomp entry tables (providers/python/member_xdecomp_boundary_door.mojo `_mani_route` -> `_table_route`)
# from their plan context, the shared family context `_NATIVE_CONTEXT`, which had no `decomp_bindings`
# (ValueError: 'decomp_bindings'). The same tables the kit connected above, added once at import.
if "decomp_bindings" in _DL_CONTEXT:
    _native_family_bridge.tables(decomp_bindings=_DL_CONTEXT["decomp_bindings"])

    def _share_decomp_cpu_image():
        # glue: a device="cpu" manifold member beside a GPU set routes to the x_decomp CPU image
        # (bindings/decomp_kit_native_door.mojo `decomp_entries_routed` reads `decomp_cpu_bindings`): the table the
        # kit context connected at the same first device="cpu" admission (registered before this one, so loaded
        # first), never at import.
        cpu = _DL_CONTEXT.get("decomp_cpu_bindings")
        if cpu is not None:
            _native_family_bridge.tables(decomp_cpu_bindings=cpu)

    _native_family_bridge.cpu_load_later(_native_family_bridge.shared_context(), _share_decomp_cpu_image)

# glue: these classes' `device=` door (`_decomp_common._DEVICE_DOORS`), once at import
_DEVICE_DOORS["dl"] = (_DL_CALL, _DL_CONTEXT)
