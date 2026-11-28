# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""MeanShift (bindings/cluster_fit_public_native_pack.mojo).

Its public name is held by `_expansion_cluster.py`, which imports this
module; `_cluster_common.py` holds the base and the family owner.
"""
# glue: once at import: the class keeps `mojolearn._expansion_cluster` as its
# module (`_cluster_common`).
globals()["__name__"] = __package__ + "._expansion_cluster"
from ._cluster_common import _NATIVE, _NATIVE_CONTEXT, _XCluster

# Reference: scikit-learn `cluster/_mean_shift.py`. Every seed's shift loop is
# one device thread over all rows in order; the default bandwidth is
# scikit-learn's `estimate_bandwidth` from the device's exact row order
# statistic.
class MeanShift(_XCluster):
    """Mean shift clustering with a flat kernel.

    Follows scikit-learn's ``MeanShift``: each seed is shifted to the mean
    of the rows within `bandwidth` until it stops moving, centers are merged
    by intensity (a center within the bandwidth of a stronger one is
    dropped), and each row is labeled with its nearest center (the lowest
    index on a tie). Input is converted to float32.

    Parameters
    ----------
    bandwidth : float or None, default None
        Radius of the flat kernel; must be positive. None estimates it as
        scikit-learn's ``estimate_bandwidth`` does (quantile 0.3 over all
        rows).
    seeds : array-like of shape (n_seeds, n_features) or None, default None
        Starting points. None uses every row, or the bins when
        `bin_seeding` is True.
    bin_seeding : bool, default False
        Seed from the rows binned on a grid of size `bandwidth` (rounding
        half to even), as in scikit-learn.
    min_bin_freq : int, default 1
        With `bin_seeding`, only bins with at least this many rows become
        seeds.
    cluster_all : bool, default True
        If True every row is labeled with its nearest center. If False,
        rows farther than `bandwidth` from every center get label -1.
    n_jobs : None
        Accepted for scikit-learn compatibility; ignored.
    max_iter : int, default 300
        Maximum shifts per seed.
    numeric_mode : str or None, default None
        Numeric mode for this estimator. None uses the process default (see
        :func:`mojolearn.set_numeric_mode`).

    Attributes
    ----------
    cluster_centers_ : Array of shape (n_clusters, n_features), float32
        Cluster centers.
    labels_ : Array of shape (n_samples,), int32
        Cluster of each training row.
    bandwidth_ : float
        Bandwidth used, given or estimated.
    n_iter_ : int
        Largest number of shifts over the seeds.
    n_features_in_ : int
        Number of features seen in `fit`.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> X = np.random.default_rng(0).random((1000, 8), dtype=np.float32)
    >>> model = mojolearn.MeanShift(bin_seeding=True).fit(X)
    >>> labels = model.labels_
    """
    # scikit-learn tags, read by `_mode.sklearn_tags`
    _estimator_type = "clusterer"
    #: This class takes `device=`: the check builds its other side as the same
    #: estimator on the other device, in this process (`_check_both.on_device`).
    _mojolearn_device = True

    #: Member ABI family 25 (XCluster), kind 2 (x_cluster/xcluster_member.mojo).
    _mojolearn_member = (25, 2)

    def __init__(self, *, bandwidth=None, seeds=None, bin_seeding=False, min_bin_freq=1,
                 cluster_all=True, n_jobs=None, max_iter=300, numeric_mode=None, device=None):
        return _NATIVE(self, "family_xc_initialize", (None, (bandwidth, seeds, bin_seeding, min_bin_freq, cluster_all, n_jobs, max_iter, numeric_mode, device,)), _NATIVE_CONTEXT)

    def fit(self, X, y=None):
        """Find the cluster centers of `X`.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training rows, converted to float32. NaN or infinity raises
            ValueError.
        y : ignored
            Present for scikit-learn compatibility.

        Returns
        -------
        self : MeanShift
            The fitted estimator.

        Raises
        ------
        ValueError
            If `bandwidth` is not positive, `seeds` has a different number
            of features than `X`, or `X` contains NaN or infinity.
        """
        return _NATIVE(self, "family_cfa_meanshift_fit", (None, X, y), _NATIVE_CONTEXT)

    def predict(self, X):
        """Assign each row of `X` to its nearest cluster center.

        A tie goes to the lowest center index.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Rows to label, converted to float32.

        Returns
        -------
        labels : Array of shape (n_samples,), int32
            Index of the nearest center for each row.

        Raises
        ------
        RuntimeError
            If the model is not fitted.
        """
        return _NATIVE(self, "family_xc_predict", (None, X), _NATIVE_CONTEXT)

    def fit_predict(self, X, y=None):
        """Fit the model on `X` and return the training labels.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training rows, converted to float32.
        y : ignored
            Present for scikit-learn compatibility.

        Returns
        -------
        labels : Array of shape (n_samples,), int32
            The fitted `labels_`.
        """
        return _NATIVE(self, "family_cfa_meanshift_fit_predict", (None, X, y), _NATIVE_CONTEXT)


# glue: once at import. The cluster door holds this class's public name and
# the family's fixed tables; imported first, this module imports it, and it
# imports every cluster algorithm module (this one included).
import importlib as _importlib  # noqa: E402
_importlib.import_module(__package__ + "._expansion_cluster")
