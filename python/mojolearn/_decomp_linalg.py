# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The dense linear-algebra functions of the decomposition family (lu_factor, lu_solve, solve, lstsq,
randomized_svd), lu_factor's resident pair, and the import-time connection of their native owner
(bindings/linalg_decomp_native_unpack.mojo).

Moved whole out of `_expansion_decomp.py` (lane py-algo-b3, 2026-11-28); `_expansion_decomp` and
`mojolearn.<name>` still name these functions.
"""

__all__ = ["lu_factor", "lu_solve", "solve", "lstsq", "randomized_svd"]


# A device-resident matrix id of the GPU binding: lu_factor's resident pair
# (`_LUPair._dev`) holds its A, LU and piv as these, assembled natively by
# bindings/linalg_decomp_native_unpack.mojo, and frees them through the binding.
class _DevBuf:
    """A device-resident matrix of the GPU binding (x_decomp/resident.mojo):
    a pooled buffer id, returned to the pool when this object dies."""
    __slots__ = ("b", "id", "n")

    def __init__(self, b, n):
        self.b, self.n = b, n
        self.id = b.x_decomp_dev_alloc(max(n, 1))

    def __del__(self):
        try:
            self.b.x_decomp_dev_free(self.id)
        except Exception:     # interpreter shutdown: the pool dies with the process
            pass


# ================================================================ TruncatedSVD explained variance
# ================================================================ PCA n_components='mle'
_LOG2, _LOGPI, _LOG2PI_D = 0.6931471805599453, 1.1447298858494002, 1.8378770664093453


# ================================================================ LU
# LAPACK getrf semantics. Partial pivoting on the largest |a[i, k]|, ties
# broken by the lowest row index. A zero pivot is kept (getrf's info > 0).
def lu_factor(a, *, numeric_mode=None, device=None):
    """LU factorization of a square matrix with partial pivoting.

    Follows ``scipy.linalg.lu_factor``: returns ``(lu, piv)``, where ``lu``
    holds the unit lower-triangular L (diagonal not stored) and U in one
    float32 matrix, and ``piv`` holds the 0-based row interchanges, applied
    in order. Pivoting picks the largest absolute value in the column; ties
    go to the lowest row. A zero pivot is kept and a ``RuntimeWarning`` is
    issued, as scipy does.

    Parameters
    ----------
    a : array-like of shape (n, n)
        The matrix to factor; must be finite.
    numeric_mode : {"identical", "fast"} or None, default None
        Numeric mode for this call. None uses the package default
        (``"identical"`` unless changed). In ``identical`` mode, Mojolearn returns
        the same bits on Apple, NVIDIA and AMD GPUs.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device, 'cpu' runs on
        the CPU and 'gpu' requires a GPU installation. Other values raise ValueError.

    Returns
    -------
    lu : ndarray of shape (n, n), float32
    piv : ndarray of shape (n,), int32
        Pass the pair to :func:`lu_solve`.

    Raises
    ------
    ValueError
        If ``a`` is not square, is empty, or contains NaN or infinity.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> A = np.random.default_rng(0).random((8, 8), dtype=np.float32) + 8 * np.eye(8, dtype=np.float32)
    >>> lu, piv = mojolearn.lu_factor(A)
    >>> x = mojolearn.lu_solve((lu, piv), np.ones(8, dtype=np.float32))
    """
    return _LINALG_CALL(None, "lu_factor", (a, numeric_mode, device), _LINALG_CONTEXT)


class _LUPair(tuple):
    """`lu_factor`'s (lu, piv), unpacked and indexed as the plain tuple
    scipy returns, plus `_qfix_a`: the float32 copy of A the factor came
    from (lane/apple-fast-q-linalg LU_QFIX). `lu_solve` uses it for one
    step of iterative refinement, x += LU^-1 (B - A x), the residual in
    float-float on the device. #: audit 2026-10-04: lu-solve / lu-factor
    synthetic relative_residual 3.26e-06 vs numpy 3.26e-08, torch-gpu
    8.23e-07. KEPT for quality 2026-10-04 (rab5-lu: 2.59e-6 -> 3.26e-8, +14-15% time)."""
    # bindings/linalg_decomp_native_unpack.mojo (`_lu_pair`) assembles the pair
    # lu_factor returns from its slots: `_qfix_a` an (n, n) float32 Array,
    # `_dev` the three `_DevBuf`s and the lu / piv arrays, or None.

    def __new__(cls, pair, a_m, dev=None):
        obj = super().__new__(cls, pair)
        obj._qfix_a = a_m
        # LU_FAST_RESIDENT: (device A, device LU, device piv, the lu and piv
        # arrays returned); `lu_solve` uses them only for this same lu / piv
        obj._dev = dev
        return obj


# LAPACK getrs semantics.
def lu_solve(lu_and_piv, b, *, trans=0, numeric_mode=None, device=None):
    """Solve a linear system from an LU factorization.

    Follows ``scipy.linalg.lu_solve``: solves ``A x = b`` (``trans=0``) or
    ``A.T x = b`` (``trans=1`` or ``2``; the same for a real matrix) with the
    pair returned by :func:`lu_factor`. A zero pivot gives 0 in that
    component of x, never infinity or NaN.

    Parameters
    ----------
    lu_and_piv : tuple (lu, piv)
        The output of :func:`lu_factor`.
    b : array-like of shape (n,) or (n, nrhs)
        Right-hand side.
    trans : {0, 1, 2}, default 0
        Which system to solve.
    numeric_mode : {"identical", "fast"} or None, default None
        Numeric mode for this call. None uses the package default
        (``"identical"`` unless changed). In ``identical`` mode, Mojolearn returns
        the same bits on Apple, NVIDIA and AMD GPUs.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device, 'cpu' runs on
        the CPU and 'gpu' requires a GPU installation. Other values raise ValueError.

    Returns
    -------
    x : ndarray of shape (n,) or (n, nrhs), float32
        Same shape as ``b``.

    Raises
    ------
    ValueError
        If ``trans`` is not 0, 1 or 2, ``piv`` holds an index outside
        [0, n), ``b`` has the wrong number of rows, or ``b`` is not finite.
    """
    return _LINALG_CALL(None, "lu_solve", (lu_and_piv, b, trans, numeric_mode, device), _LINALG_CONTEXT)


# lu_factor + lu_solve (gesv). Lane idn-dense-linalg: one binding entry
# (`x_decomp_lu_gesv`) when the binding routes there (`x_decomp_idn_flags`
# bit 1): the same launches with the factor and the pivots resident, so
# only A and B go up and X comes down; the same words, warning and refusals.
def solve(a, b, *, numeric_mode=None, device=None):
    """Solve the square linear system ``a @ x = b``.

    Follows ``numpy.linalg.solve``, computed by LU factorization with partial
    pivoting (as :func:`lu_factor` and :func:`lu_solve`). A singular matrix
    gives a ``RuntimeWarning`` rather than an exception.

    Parameters
    ----------
    a : array-like of shape (n, n)
    b : array-like of shape (n,) or (n, nrhs)
    numeric_mode : {"identical", "fast"} or None, default None
        Numeric mode for this call. None uses the package default
        (``"identical"`` unless changed). In ``identical`` mode, Mojolearn returns
        the same bits on Apple, NVIDIA and AMD GPUs.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device, 'cpu' runs on
        the CPU and 'gpu' requires a GPU installation. Other values raise ValueError.

    Returns
    -------
    x : ndarray of shape (n,) or (n, nrhs), float32

    Raises
    ------
    ValueError
        If ``a`` is not square or ``b`` has the wrong number of rows.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> A = np.random.default_rng(0).random((8, 8), dtype=np.float32) + 8 * np.eye(8, dtype=np.float32)
    >>> x = mojolearn.solve(A, np.ones(8, dtype=np.float32))
    """
    return _LINALG_CALL(None, "solve", (a, b, numeric_mode, device), _LINALG_CONTEXT)


# TOMBSTONE: _orthonormal_cols (helper of the deleted _rsvd_core) deleted 2026-11-08 by bddde2ea2e; code recoverable at 41ffcec665.
# Restore: git apply experiments/removed/dead_python_loops.patch


# TOMBSTONE: _flip_u (orphan helper: the native linalg door flips the signs) deleted 2026-11-08 by bddde2ea2e; code recoverable at 41ffcec665.
# Restore: git apply experiments/removed/dead_python_loops.patch


# Halko et al.; RAFT `linalg/rsvd.cuh` is the same scheme. The Gaussian
# test matrix is the lane's Philox stream. Every power iteration
# re-orthonormalizes by the two-pass Householder-R solve whatever
# `power_iteration_normalizer` says: 'LU', 'QR' and 'none' span the same
# subspace, only the rounding of the basis differs. The small SVD of
# Q^T M is exact (Gram eigh).
def randomized_svd(M, n_components, *, n_oversamples=10, n_iter="auto", power_iteration_normalizer="auto",
                   transpose="auto", flip_sign=True, random_state=None, numeric_mode=None, device=None):
    """Truncated SVD by randomized range finding.

    Follows scikit-learn's ``utils.extmath.randomized_svd`` (Halko et al.).
    Every power iteration re-orthonormalizes with a QR step whatever
    ``power_iteration_normalizer`` says (all choices span the same
    subspace), and the random test matrix comes from mojolearn's own
    generator, so results differ slightly from scikit-learn's for the same
    seed.

    Parameters
    ----------
    M : array-like or scipy.sparse matrix of shape (n_samples, n_features)
    n_components : int
        Number of singular values and vectors; between 1 and
        ``min(n_samples, n_features)``.
    n_oversamples : int, default 10
        Extra random vectors used to sample the range.
    n_iter : int or "auto", default "auto"
        Power iterations. ``"auto"`` uses 7 when ``n_components < 0.1 *
        min(M.shape)``, else 4.
    power_iteration_normalizer : {"auto", "QR", "LU", "none"}, default "auto"
        Accepted for scikit-learn compatibility; see above.
    transpose : bool or "auto", default "auto"
        Work on ``M.T``; ``"auto"`` does so when M has more columns than rows.
    flip_sign : bool, default True
        Make the largest-magnitude entry of each column of U positive, as
        scikit-learn's ``svd_flip``.
    random_state : int or None, default None
        Seed of the random test matrix; None means 0.
    numeric_mode : {"identical", "fast"} or None, default None
        Numeric mode for this call. None uses the package default
        (``"identical"`` unless changed). In ``identical`` mode, Mojolearn returns
        the same bits on Apple, NVIDIA and AMD GPUs.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device, 'cpu' runs on
        the CPU and 'gpu' requires a GPU installation. Other values raise ValueError.

    Returns
    -------
    U : ndarray of shape (n_samples, n_components), float32
    s : ndarray of shape (n_components,), float32
        Singular values, descending.
    Vt : ndarray of shape (n_components, n_features), float32

    Raises
    ------
    ValueError
        If ``n_components`` is out of range, ``power_iteration_normalizer`` is
        unknown, or M is numerically zero.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> X = np.random.default_rng(0).random((1000, 50), dtype=np.float32)
    >>> U, s, Vt = mojolearn.randomized_svd(X, 5, random_state=0)
    """
    return _LINALG_CALL(None, "randomized_svd", (M, n_components, n_oversamples, n_iter, power_iteration_normalizer,
                                                    transpose, flip_sign, random_state, numeric_mode, device), _LINALG_CONTEXT)


# TOMBSTONE: _rsvd_core (dead Python power-iteration loop: randomized_svd routes to the native linalg door) deleted 2026-11-08 by bddde2ea2e; code recoverable at 41ffcec665.
# Restore: git apply experiments/removed/dead_python_loops.patch


# A tall a with N + nrhs <= 512 takes the blocked TSQR of [a | b] and the
# SVD of its small R (`_tsqr_lstsq_core`); any other shape the QR +
# one-sided Jacobi SVD of a (or of a^T).
def lstsq(a, b, rcond=None, *, numeric_mode=None, device=None):
    """Least-squares solution of ``a @ x = b``.

    Follows ``numpy.linalg.lstsq``, solved through the SVD of ``a``.
    Singular values at or below ``rcond * s.max()`` are treated as zero.

    Parameters
    ----------
    a : array-like of shape (M, N)
    b : array-like of shape (M,) or (M, K)
    rcond : float or None, default None
        Relative cutoff for small singular values. None uses float32
        machine epsilon times ``max(M, N)``.
    numeric_mode : {"identical", "fast"} or None, default None
        Numeric mode for this call. None uses the package default
        (``"identical"`` unless changed). In ``identical`` mode, Mojolearn returns
        the same bits on Apple, NVIDIA and AMD GPUs.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device, 'cpu' runs on
        the CPU and 'gpu' requires a GPU installation. Other values raise ValueError.

    Returns
    -------
    x : ndarray of shape (N,) or (N, K), float32
    residuals : ndarray of shape (K,) or (0,), float32
        Squared column norms of ``b - a @ x`` when ``rank == N < M``;
        otherwise empty.
    rank : int
        Effective rank of ``a``.
    s : ndarray of shape (min(M, N),), float32
        Singular values of ``a``, descending.

    Raises
    ------
    ValueError
        If ``a`` and ``b`` have different numbers of rows.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> A = rng.random((100, 4), dtype=np.float32)
    >>> x, res, rank, s = mojolearn.lstsq(A, rng.random(100, dtype=np.float32))
    """
    return _LINALG_CALL(None, "lstsq", (a, b, rcond, numeric_mode, device), _LINALG_CONTEXT)



from ._native_decomp_kit_bridge import connect_public as _connect_decomp_kit  # noqa: E402
# The native linear-algebra owner (bindings/linalg_decomp_native_unpack.mojo):
# randomized_svd, solve, lstsq, lu_factor and lu_solve. lu_factor returns an
# `_LUPair` whose device buffers are `_DevBuf`s.
_LINALG_CALL, _LINALG_CONTEXT = _connect_decomp_kit("linalg_decomp_native_call", lu_pair_class=_LUPair,
                                                    lu_device_buffer=_DevBuf)
