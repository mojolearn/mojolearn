# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""AlternatingLeastSquares and the import-time connection of its native owner
(bindings/als_native_door.mojo).

Moved whole out of `_expansion_decomp.py` (lane py-algo-b3, 2026-11-28); `_expansion_decomp` and
`mojolearn.AlternatingLeastSquares` still name this class.
"""
from ._decomp_common import _Base, available_if

__all__ = ["AlternatingLeastSquares"]


# ================================================================ implicit ALS
# Reference: the `implicit` library's `als.py` and
# `cpu/_als.pyx::least_squares` (exact solver) and `_least_squares_cg`
# (use_cg=True; x_decomp/cells.mojo `als_cg_row`, DEVIATION 5321). Factors
# start as Philox uniform draws * 0.01; each iteration solves every user row
# then every item row as one batched Cholesky per row (one thread per row,
# sums in a fixed order). The default stays use_cg=False, the exact solve,
# so existing fits keep their bits.
class AlternatingLeastSquares(_Base):
    """Implicit-feedback matrix factorization by alternating least squares.

    The method of Hu, Koren and Volinsky (2008), following the ``implicit``
    library: confidence is ``alpha * user_items``, and each iteration solves
    for every user's factors and then every item's. Unlike ``implicit``,
    ``use_cg`` defaults to False (the exact solve), and ``user_items`` is
    held dense (0 means no interaction; a ``scipy.sparse`` matrix is
    densified).

    Parameters
    ----------
    factors : int, default 100
        Number of latent factors.
    regularization : float, default 0.01
        L2 penalty on the factors.
    alpha : float, default 1.0
        Confidence scale applied to ``user_items``.
    iterations : int, default 15
        Number of alternating sweeps.
    use_cg : bool, default False
        Use ``implicit``'s conjugate-gradient solver (``cg_steps`` steps per
        row per half-sweep) instead of the exact Cholesky solve.
    calculate_training_loss : bool, default False
        Record ``training_loss_`` after every iteration (``implicit``'s loss).
    random_state : int or None, default None
        Seed of the starting factors; None means 0.
    numeric_mode : {"identical", "fast"} or None, default None
        Numeric mode for this estimator. None uses the package default
        (``"identical"`` unless changed). In ``identical`` mode, Mojolearn returns
        the same bits on Apple, NVIDIA and AMD GPUs.
    cg_steps : int, default 3
        Conjugate-gradient steps per row with ``use_cg=True``; must be at
        least 1.

    Attributes
    ----------
    user_factors, user_factors_ : ndarray of shape (n_users, factors)
    item_factors, item_factors_ : ndarray of shape (n_items, factors)
    training_loss_ : list of float
        Only with ``calculate_training_loss=True``.
    fit_loop_ : tuple of (int, float)
        The number of iterations the last fit ran (sweeps, ``iterations``) and the time in
        milliseconds its iteration loop took, from the start of the first
        iteration to the end of the last.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> R = (np.random.default_rng(0).random((200, 50)) < 0.05).astype(np.float32)
    >>> als = mojolearn.AlternatingLeastSquares(factors=8, iterations=5, random_state=0).fit(R)
    >>> ids, scores = als.recommend(0, R, N=5)
    """
    # One native call per public method; its owner runs the whole lifecycle
    # (bindings/decomp_public_lifecycle_unpack.mojo), so `_mode` installs no wrappers.
    _mojolearn_native_public = True

    _parameters = ("factors", "regularization", "alpha", "iterations", "use_cg", "cg_steps",
                   "calculate_training_loss", "random_state", "numeric_mode", "device")

    # Takes `device=`: the x_decomp entries of fit, recommend and similar_items
    # are the estimator's (bindings/als_native_door.mojo).
    _mojolearn_device = True

    def __init__(self, factors=100, regularization=0.01, alpha=1.0, iterations=15, use_cg=False,
                 calculate_training_loss=False, random_state=None, numeric_mode=None, cg_steps=3, device=None):
        self.factors, self.regularization, self.alpha, self.iterations = factors, regularization, alpha, iterations
        self.use_cg, self.calculate_training_loss = use_cg, calculate_training_loss
        self.random_state, self.numeric_mode, self.cg_steps = random_state, numeric_mode, cg_steps
        self.device = device

    # fit, recommend and similar_items are one call each into the native
    # AlternatingLeastSquares owner (bindings/als_native_door.mojo).

    def fit(self, user_items, show_progress=False):
        """Fit user and item factors.

        Parameters
        ----------
        user_items : array-like of shape (n_users, n_items)
            Interaction strengths; 0 means no interaction. A
            ``scipy.sparse`` matrix is densified.
        show_progress : bool, default False
            Accepted for ``implicit`` compatibility; nothing is shown.

        Returns
        -------
        self

        Raises
        ------
        ValueError
            If ``use_cg=True`` and ``cg_steps < 1``.
        """
        return _ALS_CALL(self, "fit", (user_items,), _ALS_CONTEXT)

    # A recommender has no transform, so it has no fit_transform either.
    @available_if(lambda self: hasattr(self, "transform"))
    def fit_transform(self, X, y=None):
        """Not available: this estimator has no ``transform``."""
        raise AttributeError(f"'{type(self).__name__}' object has no attribute 'fit_transform'")

    def recommend(self, userid, user_items, N=10, filter_already_liked_items=True):
        """Return the top N items for one user.

        Items are ranked by the dot product of user and item factors, ties
        going to the lower item id.

        Parameters
        ----------
        userid : int
            Row of the user.
        user_items : array-like of shape (n_users, n_items) or (1, n_items), or None
            Interactions used to filter items the user already has: row
            ``userid``, or the single row given.
        N : int, default 10
            Number of items to return; must be non-negative.
        filter_already_liked_items : bool, default True
            Skip items with a nonzero entry in the user's row.

        Returns
        -------
        ids : ndarray of shape (<= N,), int32
        scores : ndarray of shape (<= N,), float32

        Raises
        ------
        ValueError
            If ``N`` is negative or ``user_items`` has no matching row.
        """
        return _ALS_CALL(self, "recommend", (userid, user_items, N, filter_already_liked_items), _ALS_CONTEXT)

    def similar_items(self, itemid, N=10):
        """Return the N items most similar to one item.

        Similarity is the cosine of the item factors. The item itself is
        included, as ``implicit`` returns it.

        Parameters
        ----------
        itemid : int
        N : int, default 10
            Must be non-negative.

        Returns
        -------
        ids : ndarray of shape (<= N,), int32
        scores : ndarray of shape (<= N,), float32
        """
        return _ALS_CALL(self, "similar_items", (itemid, N), _ALS_CONTEXT)

    def vendor_used(self):
        """The backend this estimator runs on.

        Returns
        -------
        str
            ``'metal'``, ``'cuda'``, ``'hip'`` or ``'cpu'``, read from the
            compiled binary the estimator uses.
        """
        return _ALS_CALL(self, "vendor_used", (), _ALS_CONTEXT)

    def numeric_mode_used(self):
        """The numeric mode this estimator runs in.

        Returns
        -------
        str
            ``'identical'`` or ``'fast'``, read from the compiled binary the
            estimator uses, not from the argument it was given.
        """
        return _ALS_CALL(self, "numeric_mode_used", (), _ALS_CONTEXT)


from ._native_decomp_kit_bridge import connect_public as _connect_decomp_kit  # noqa: E402
# The native AlternatingLeastSquares owner (bindings/als_native_door.mojo).
_ALS_CALL, _ALS_CONTEXT = _connect_decomp_kit("als_native_call")
