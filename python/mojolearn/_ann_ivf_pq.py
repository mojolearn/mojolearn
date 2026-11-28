# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""IVFPQIndex (bindings/neighbors_ann_native_door.mojo).

Its public name is held by `_expansion_ann.py`, which imports this module and
registers its save schema; `_ann_common.py` holds the bases and the owners.
"""
# glue: once at import: the class keeps `mojolearn._expansion_ann` as its
# module (`_ann_common`).
globals()["__name__"] = __package__ + "._expansion_ann"
from ._mode import NumericModeMixin
from ._ann_common import _FAMILY, _FAMILY_CONTEXT, _AnnResident, _AnnSaved, _ann_int, _native_ann_method

# IDENTICAL by construction: fixed-order codebook training and code sums,
# ties broken by index (x_ann/ivf_pq_core.mojo).
class IVFPQIndex(_AnnResident, _AnnSaved, NumericModeMixin):
    """Approximate nearest-neighbor index with inverted lists and product quantization (IVF-PQ).

    Follows cuVS's ``ivf_pq``. `fit` trains a k-means coarse quantizer that
    splits the rows into `n_lists` lists, then encodes each row with product
    quantization: the features are split into `pq_dim` subspaces and each
    subspace is stored as one of ``2**pq_bits`` codebook entries. `search`
    scans the `n_probes` lists nearest each query and returns approximate
    squared Euclidean distances computed from the codes. Codebook training
    and code sums run in a fixed order and ties are broken by row id, so the
    results are reproducible. On a GPU the fitted index stays on the device
    between searches; each search uploads only its queries.

    Parameters
    ----------
    n_lists : int
        Number of inverted lists (k-means clusters). Must be in
        ``[1, n_samples]``.
    n_probes : int
        Number of lists scanned per query. Required, with no default; a value
        greater than `n_lists` raises an error rather than being clamped.
    pq_dim : int, default 4
        Number of PQ subspaces. Must be in ``[1, n_features]``; the features
        are zero-padded up to a multiple of `pq_dim`.
    pq_bits : int, default 8
        Bits per code, so each subspace has ``2**pq_bits`` codebook entries.
        Must be in ``[1, 8]``.
    n_neighbors : int, default 8
        Number of neighbors `search` returns per query.
    kmeans_n_iters : int, default 20
        k-means iterations for the coarse quantizer.
    pq_kmeans_n_iters : int, default 20
        k-means iterations for each subspace codebook.
    random_state : int, default 0
        Seed for the k-means initializations.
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
    codebooks_ : ndarray of shape (pq_dim, 2**pq_bits, ``pq_len_``), float32
        One codebook per subspace.
    codes_ : ndarray of shape (n_samples, pq_dim), int32
        PQ code of every indexed row.
    n_features_in_ : int
        Number of features seen during `fit`.
    n_rows_ : int
        Number of indexed rows.
    n_lists_, pq_dim_, pq_bits_ : int
        The fitted values of `n_lists`, `pq_dim` and `pq_bits`.
    ``pq_len_`` : int
        Features per subspace, ``ceil(n_features / pq_dim)``.
    n_candidates_ : ndarray of shape (n_queries,), int32
        Set by `search`: how many indexed rows each query scanned.

    Raises
    ------
    TypeError
        If an integer parameter is not an int.
    ValueError
        If `n_lists`, `pq_dim` or `pq_bits` is out of range.

    See Also
    --------
    IVFIndex : IVF without compression (exact distances within probed lists).
    refine : Re-rank candidates with exact distances.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> X = np.random.default_rng(0).random((1000, 8), dtype=np.float32)
    >>> index = mojolearn.IVFPQIndex(n_lists=16, n_probes=4, n_neighbors=5).fit(X)
    >>> distances, indices = index.search(X[:10])
    >>> indices.shape
    (10, 5)
    """

    _BINDING = "_mojolearn_x_ann"
    _NAME = "IVFPQIndex"
    _SAVE_FORMAT = "mojolearn-ivf-pq-1"
    _SAVE_PARAMS = ("n_lists", "n_probes", "pq_dim", "pq_bits", "n_neighbors", "kmeans_n_iters",
                    "pq_kmeans_n_iters", "random_state")
    _SAVE_FITTED = ("n_features_in_", "n_rows_", "n_lists_", "pq_dim_", "pq_bits_", "pq_len_")
    _SAVE_ARRAYS = (("centers_", "<f4"), ("list_offsets_", "<i4"), ("list_indices_", "<i4"),
                    ("codebooks_", "<f4"), ("codes_", "<i4"))

    #: This class takes `device=`: its doors take every compiled module from the
    #: estimator's device route, and the check builds its other side as the same
    #: estimator on the other device, in this process (`_check_both.on_device`).
    _mojolearn_device = True

    def __init__(self, n_lists, n_probes, pq_dim=4, pq_bits=8, n_neighbors=8, kmeans_n_iters=20,
                 pq_kmeans_n_iters=20, random_state=0, *, device=None):
        self.n_lists = n_lists
        self.n_probes = n_probes
        self.pq_dim = pq_dim
        self.pq_bits = pq_bits
        self.n_neighbors = n_neighbors
        self.kmeans_n_iters = kmeans_n_iters
        self.pq_kmeans_n_iters = pq_kmeans_n_iters
        self.random_state = random_state
        self.device = device

    _KIND = 0

    def _p(self, name):
        return _ann_int(self._NAME, name, getattr(self, name))

    # `codes_` of a RESIDENT fit (lane fg-ivf A7) is made on first read by the
    # native attribute slot connected at import (bindings/neighbor_query_native_door.mojo
    # `neighbor_query_attribute_c`, `ann_pq_materialize`); there is no Python
    # `__getattr__`.

    def _is_built(self):
        d = self.__dict__
        return "codes_" in d or "_device_codes" in d

    def __getstate__(self):
        return _FAMILY(self, "family_xn_ann_getstate", (), _FAMILY_CONTEXT)

    # IVFPQIndex's save is _AnnSaved's shared native one: a resident fit's `codes_`,
    # held only on the device, is exported into the file by the binding's
    # x_ann_index_export_codes, leaving the index unchanged. (Its identical
    # copy here was deleted by lane py-dedupe, 2026-11-15.)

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
        self : IVFPQIndex
            The fitted index.
        """
        return _FAMILY(self, "family_xn_ann_pq_fit", (None, X, y), _FAMILY_CONTEXT)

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
        return _FAMILY(self, "family_xn_ann_pq_search", (None, queries, filter), _FAMILY_CONTEXT)


# glue: once at import. The ANN door holds this class's public name; imported
# first, this module imports it, and it imports every ANN module (this one
# included).
import importlib as _importlib  # noqa: E402
_importlib.import_module(__package__ + "._expansion_ann")
