# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""IVFSQIndex (bindings/neighbors_ann_native_door.mojo).

Its public name is held by `_expansion_ann.py`, which imports this module and
registers its save schema; `_ann_common.py` holds the bases and the owners.
"""
# glue: once at import: the class keeps `mojolearn._expansion_ann` as its
# module (`_ann_common`).
globals()["__name__"] = __package__ + "._expansion_ann"
from ._mode import NumericModeMixin
from ._ann_common import _FAMILY, _FAMILY_CONTEXT, _AnnResident, _AnnSaved, _ann_int, _native_ann_method

# IDENTICAL by construction (x_ann/ivf_sq_core.mojo).
class IVFSQIndex(_AnnResident, _AnnSaved, NumericModeMixin):
    """Approximate nearest-neighbor index with inverted lists and 8-bit scalar quantization (IVF-SQ).

    Follows cuVS's ``ivf_sq``. `fit` trains the same k-means coarse quantizer
    as `IVFPQIndex`, then stores each row's residual (row minus its list
    center) quantized to 8 bits per feature, using cuVS's per-feature range
    with a 5% margin. `search` scans the decoded residuals of the `n_probes`
    lists nearest each query and returns approximate squared Euclidean
    distances. Results are reproducible. On a GPU the fitted index stays on
    the device between searches; each search uploads only its queries.

    Parameters
    ----------
    n_lists : int
        Number of inverted lists (k-means clusters). Must be in
        ``[1, n_samples]``.
    n_probes : int
        Number of lists scanned per query. Required, with no default.
    n_neighbors : int, default 8
        Number of neighbors `search` returns per query.
    kmeans_n_iters : int, default 20
        k-means iterations for the coarse quantizer.
    random_state : int, default 0
        Seed for the k-means initialization.
    max_train_points_per_cluster : int or None, default None
        Size of the training sample, as cuVS's ``ivf_sq`` parameter of the
        same name. With an int ``m``, the coarse k-means and the quantization
        ranges are both trained on ``min(n_samples, m * n_lists)`` evenly
        spaced rows, and every row is still indexed. None keeps the default:
        the k-means trains on an evenly spaced subset of the rows and the
        quantization ranges on every row. Must be positive.
    numeric_mode : str or None, default None
        Numeric mode for this estimator; None uses the package default set
        with `mojolearn.set_numeric_mode`.

    Attributes
    ----------
    centers_ : ndarray of shape (n_lists, n_features), float32
        Coarse quantizer centers.
    list_offsets_ : ndarray of shape (n_lists + 1,), int32
        Start of each list in `list_indices_`.
    list_indices_ : ndarray of shape (n_samples,), int32
        Original row ids, grouped by list.
    sq_vmin_ : ndarray of shape (n_features,), float32
        Lower end of each feature's quantization range.
    sq_delta_ : ndarray of shape (n_features,), float32
        Quantization step of each feature.
    codes_ : ndarray of shape (n_samples, n_features), int32
        8-bit code of every residual value.
    n_features_in_ : int
        Number of features seen during `fit`.
    n_rows_ : int
        Number of indexed rows.
    n_lists_ : int
        The fitted value of `n_lists`.
    n_candidates_ : ndarray of shape (n_queries,), int32
        Set by `search`: how many indexed rows each query scanned.

    Raises
    ------
    TypeError
        If an integer parameter is not an int.
    ValueError
        If `n_lists` is out of range or `max_train_points_per_cluster` is not
        positive.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> X = np.random.default_rng(0).random((1000, 8), dtype=np.float32)
    >>> index = mojolearn.IVFSQIndex(n_lists=16, n_probes=4, n_neighbors=5).fit(X)
    >>> distances, indices = index.search(X[:10])
    >>> indices.shape
    (10, 5)

    Training on at most 32 rows per list:

    >>> index = mojolearn.IVFSQIndex(n_lists=16, n_probes=4, n_neighbors=5,
    ...                              max_train_points_per_cluster=32).fit(X)
    """

    _BINDING = "_mojolearn_x_ann"
    _SAVE_FORMAT = "mojolearn-ivf-sq-1"
    _SAVE_PARAMS = ("n_lists", "n_probes", "n_neighbors", "kmeans_n_iters", "random_state")
    _SAVE_FITTED = ("n_features_in_", "n_rows_", "n_lists_")
    _SAVE_ARRAYS = (("centers_", "<f4"), ("list_offsets_", "<i4"), ("list_indices_", "<i4"),
                    ("sq_vmin_", "<f4"), ("sq_delta_", "<f4"), ("codes_", "<i4"))

    #: This class takes `device=`: its doors take every compiled module from the
    #: estimator's device route, and the check builds its other side as the same
    #: estimator on the other device, in this process (`_check_both.on_device`).
    _mojolearn_device = True

    def __init__(self, n_lists, n_probes, n_neighbors=8, kmeans_n_iters=20, random_state=0,
                 max_train_points_per_cluster=None, *, device=None):
        self.n_lists = n_lists
        self.n_probes = n_probes
        self.n_neighbors = n_neighbors
        self.kmeans_n_iters = kmeans_n_iters
        self.random_state = random_state
        # release-0845: cuVS ivf_sq's training-sample size (ivf_sq_build.cuh:461-470); the
        # binding's train_rows_per_list (x_ann/ivf_pq_device.mojo ivf_sq_build_device). Not in
        # _SAVE_PARAMS: it shapes only the build, and files saved before it still load.
        self.max_train_points_per_cluster = max_train_points_per_cluster
        self.device = device

    _KIND = 1

    def _p(self, name):
        return _ann_int("IVFSQIndex", name, getattr(self, name))

    @_native_ann_method
    def fit(self, X, y=None):
        """Build the index from `X`.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Rows to index, converted to float32.
        y : None
            Ignored.

        Returns
        -------
        self : IVFSQIndex
            The fitted index.
        """
        return _FAMILY(self, "family_xn_ann_sq_fit", (None, X, y), _FAMILY_CONTEXT)

    @_native_ann_method
    def search(self, queries, filter=None):
        """Find the approximate nearest indexed rows of each query.

        Parameters
        ----------
        queries : array-like of shape (n_queries, n_features)
            Query rows, converted to float32.
        filter : array-like of bool, shape (n_rows_,), optional
            One flag per indexed row; a row flagged False is never returned
            (cuVS's sample filter, applied before scoring).

        Returns
        -------
        distances : ndarray of shape (n_queries, n_neighbors), float32
            Approximate squared Euclidean distances, ascending.
        indices : ndarray of shape (n_queries, n_neighbors), int32
            Original row ids of the neighbors. A query whose probed lists hold
            fewer than `n_neighbors` rows is padded with distance ``inf`` and
            id ``-1``.

        Raises
        ------
        ValueError
            If the index is not fitted, the queries have a different number of
            features, or `filter` has the wrong shape or dtype.
        """
        return _FAMILY(self, "family_xn_ann_sq_search", (None, queries, filter), _FAMILY_CONTEXT)


# glue: once at import. The ANN door holds this class's public name; imported
# first, this module imports it, and it imports every ANN module (this one
# included).
import importlib as _importlib  # noqa: E402
_importlib.import_module(__package__ + "._expansion_ann")

