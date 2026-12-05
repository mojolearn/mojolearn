# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""AffinityPropagation (bindings/cluster_fit_public_native_pack.mojo).

Its public name is held by `_expansion_cluster.py`, which imports this
module; `_cluster_common.py` holds the base and the family owner.
"""
from ._cluster_common import _NATIVE, _NATIVE_CONTEXT, _XCluster, _enter_cluster_class

# Reference: scikit-learn `cluster/_affinity_propagation.py`. The
# responsibility and availability updates run on the device over the resident
# n x n matrices; the convergence window, the exemplar refinement and the
# labels are the reference's. The tie noise is the reference's formula with
# normals from the lane's seeded stream, not NumPy's.
class AffinityPropagation(_XCluster):
    """Affinity propagation clustering.

    Follows scikit-learn's ``AffinityPropagation``: responsibility and
    availability messages are exchanged until the set of exemplars is
    stable for `convergence_iter` iterations. The similarity is minus the
    squared euclidean distance, or a precomputed matrix. The small noise
    that breaks ties is drawn from this library's own seeded random stream
    rather than NumPy's, so results agree with scikit-learn's within a
    tolerance. Memory grows with the square of the number of rows. Input is
    converted to float32.

    Parameters
    ----------
    damping : float in [0.5, 1), default 0.5
        Damping of the message updates.
    max_iter : int, default 200
        Maximum number of iterations; must be at least 1.
    convergence_iter : int, default 15
        Number of iterations with no change in the exemplars that stops the
        fit; must be at least 1.
    copy : bool, default True
        Accepted for scikit-learn compatibility; `X` is never modified.
    preference : float, array-like of shape (n_samples,) or None, default None
        Preference of each row to be an exemplar. None uses the median of
        the similarities, as in scikit-learn.
    affinity : {'euclidean', 'precomputed'}, default 'euclidean'
        With 'precomputed', `X` is a square similarity matrix.
    verbose : bool, default False
        Accepted for scikit-learn compatibility; nothing is printed.
    random_state : int or None, default None
        Non-negative seed of the tie-breaking noise. None means 0. A NumPy
        ``RandomState`` is not accepted.
    numeric_mode : str or None, default None
        Numeric mode for this estimator. None uses the process default (see
        :func:`mojolearn.set_numeric_mode`).

    Attributes
    ----------
    cluster_centers_indices_ : Array of shape (n_clusters,), int32
        Row indices of the exemplars.
    cluster_centers_ : Array of shape (n_clusters, n_features), float32
        The exemplar rows. Not set with ``affinity='precomputed'``.
    labels_ : Array of shape (n_samples,), int32
        Cluster of each training row.
    affinity_matrix_ : Array of shape (n_samples, n_samples), float32
        The similarity matrix used.
    message_diag_ : Array of shape (2 * n_samples,), float32
        Diagonals of the final messages: the availabilities ``A[i, i]``,
        then the responsibilities ``R[i, i]``.
    n_iter_ : int
        Number of iterations run.
    n_features_in_ : int
        Number of features seen in `fit`.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> X = np.random.default_rng(0).random((500, 4), dtype=np.float32)
    >>> model = mojolearn.AffinityPropagation(random_state=0).fit(X)
    >>> labels = model.predict(X)
    """
    # scikit-learn tags, read by `_mode.sklearn_tags`
    _estimator_type = "clusterer"
    #: This class takes `device=`: the check builds its other side as the same
    #: estimator on the other device, in this process (`_check_both.on_device`).
    _mojolearn_device = True

    #: Member ABI family 25 (XCluster), kind 4 (x_cluster/xcluster_member.mojo).
    _mojolearn_member = (25, 4)

    def __init__(self, *, damping=0.5, max_iter=200, convergence_iter=15, copy=True,
                 preference=None, affinity="euclidean", verbose=False, random_state=None, numeric_mode=None, device=None):
        return _NATIVE(self, "family_xc_initialize", (None, (damping, max_iter, convergence_iter, copy, preference, affinity, verbose, random_state, numeric_mode, device,)), _NATIVE_CONTEXT)

    def fit(self, X, y=None):
        """Find the exemplars of `X`.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training rows, or a square similarity matrix with
            ``affinity='precomputed'``. Converted to float32; NaN or
            infinity raises ValueError.
        y : ignored
            Present for scikit-learn compatibility.

        Returns
        -------
        self : AffinityPropagation
            The fitted estimator.

        Raises
        ------
        ValueError
            If `affinity`, `damping`, `max_iter`, `convergence_iter` or
            `preference` is invalid, or a precomputed matrix is not square.
        """
        return _NATIVE(self, "family_cfa_ap_fit", (None, X, y), _NATIVE_CONTEXT)

    def predict(self, X):
        """Assign each row of `X` to its nearest exemplar.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Rows to label, converted to float32.

        Returns
        -------
        labels : Array of shape (n_samples,), int32
            Cluster of each row; every row gets -1 when the fit found no
            exemplars.

        Raises
        ------
        RuntimeError
            If the model is not fitted.
        ValueError
            If ``affinity='precomputed'``.
        """
        return _NATIVE(self, "family_xc_ap_predict", (None, X), _NATIVE_CONTEXT)

    def fit_predict(self, X, y=None):
        """Fit the model on `X` and return the training labels.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training rows, or a square similarity matrix with
            ``affinity='precomputed'``.
        y : ignored
            Present for scikit-learn compatibility.

        Returns
        -------
        labels : Array of shape (n_samples,), int32
            The fitted `labels_`.
        """
        return _NATIVE(self, "family_cfa_ap_fit_predict", (None, X, y), _NATIVE_CONTEXT)


# glue: once at import. The cluster door holds this class's public name and
# the family's fixed tables; imported first, this module imports it, and it
# imports every cluster algorithm module (this one included).
# Fixed fields replaced by the existing native fit owners, for callback-free release.
_enter_cluster_class(AffinityPropagation, ('affinity_matrix_', 'cluster_centers_', 'cluster_centers_indices_', 'labels_', 'message_diag_', 'n_features_in_', 'n_iter_'))
from . import _expansion_cluster  # noqa: E402,F401
