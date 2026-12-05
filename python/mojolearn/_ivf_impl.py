# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""`IVFIndex` (cuVS `ivf_flat`), EXPOSED 2026-09-14.

The Python half of `bindings/_mojolearn_ivf.mojo`, the door of
`ivf/estimator.mojo` (cuVS `ivf_flat`, CSR lists). The index is RESIDENT
in the binding from the first search on (`ivf/resident.mojo`, the closure
of DEVIATION 1804, lane/py-dn-ann 2026-09-28): later searches upload only
their queries. `pixi run check-ivf` reads ALL OK at IDENTICAL on the Apple
M4, an NVIDIA H100 and an AMD MI300X with one card (1e7c1702) on all three
(bench/results/ivf_embed_km_legs_2026-09-14/README.md). `IVFFlat` is kept
as an alias of the same class for the names already written down.

BUILD, THEN SEARCH (lane/inference-embedding-ivf-cholesky, 2026-09-15).
`fit(X)` builds the index on the GPU (`ivf_flat_build`) and keeps it as five
arrays: `centers_` (n_lists, dim), `center_norms_` (n_lists,), squared,
`list_offsets_` (n_lists + 1,) int32, `list_indices_` (n,) int32 (the
ORIGINAL row ids, ascending within each list) and `list_data_` (n, dim).
`search(queries)` answers from them (`ivf_flat_search`). The two calls are
`ivf_flat_build_host` and `ivf_flat_search_host`, the halves the one-card
`ivf_flat_build_and_search` entry runs, over host lists the upload copies,
so the answers are the bytes the one-call door returned. Before this split
the index did not cross and nothing could be saved.

`save(path)` writes the index (format `mojolearn-ivf-flat-1`); `load(path)`
reads it back, admitted by the binding's `ivf_validate_index_arrays` at the
first search. On a CPU-only install `search` on a loaded index is public
inference through `_mojolearn_ivf_search_host`, which carries no build; `fit`
there refuses outside the internal reference context.

`n_probes` has no default (policy 1) and `n_probes > n_lists` raises on the
Mojo host rather than clamping (policy 2). `metric='sqeuclidean'` is cuVS's
`L2Expanded` (squared distances) and `'euclidean'` its `L2SqrtExpanded`. On
one index the ids and their order are the same under both and the distances
differ by the root; a build under each metric trains the k-means quantizer
on a different reduction, so at `n_probes < n_lists` the answers can differ
(policy 4, corrected 2026-09-14). The metric is a property of the BUILT
index: `search` refuses by name when `metric` no longer names it.

`metric='euclidean'` (L2SqrtExpanded) WAS REFUSED AT THIS DOOR from its
exposure until the fix on 2026-09-14 (fix/ivf-l2sqrt). On the Apple M4 it
returned 0.0 for every distance and ids that were not the nearest rows. The
cause: the build and the search filled the row-norm launch's sqrt flag from
`metric_is_sqrt(metric)`, so every norm was rooted and the expanded distance
`||q|| + ||y|| - 2 q.y` clamped to zero. The norms are squared under both
metrics now, the coarse step and the candidates are scored and selected
squared, and the root is taken over the `k` selected distances
(`ivf/impl/neighbors/ivf_common.mojo::postprocess_distances`), which is
where cuVS takes it. `ivf/checks/ivf_check.mojo::check_l2_sqrt_is_the_root_of_l2`
searches the metric; the identity_break lane is `ivf-euclidean`.
"""
from . import _native_archive_bridge, _native_family_bridge
from ._mode import NumericModeMixin
from ._native_neighbor_queries import native_method as _native_query_method

# The compiled saved-model owner, connected once at import (`save`/`load`).
_ARCHIVE, _ARCHIVE_CONTEXT = _native_archive_bridge.connect()
# The compiled family owner, connected once at import: `fit` is one native
# call (bindings/neighbors_ann_native_door.mojo); its metric and mode tables are
# added to the shared context below them.
_FAMILY, _FAMILY_CONTEXT = _native_family_bridge.connect("cluster")  # family_xn_*: the cluster door (lane family-door-1)

_MODE_CODE = {"fast": 0, "identical": 1}

METRIC_L2_EXPANDED = 0
METRIC_L2_SQRT_EXPANDED = 1
_METRICS = {
    "sqeuclidean": METRIC_L2_EXPANDED,
    "l2_expanded": METRIC_L2_EXPANDED,
    "euclidean": METRIC_L2_SQRT_EXPANDED,
    "l2_sqrt_expanded": METRIC_L2_SQRT_EXPANDED,
    "l2": METRIC_L2_SQRT_EXPANDED,
}
_METRIC_NAMES = {METRIC_L2_EXPANDED: "sqeuclidean", METRIC_L2_SQRT_EXPANDED: "euclidean"}

# The tables IVFIndex.fit's native owner reads (bindings/neighbors_ann_native_door.mojo:
# the metric code and the binary's mode check).
_native_family_bridge.tables(family_xn_ann_ivf_metrics=dict(_METRICS), family_xn_ann_ivf_mode_codes=dict(_MODE_CODE))

#: The saved-index format tag (`save`, `load`, `mojolearn.host_model`).
_IVF_FORMAT = "mojolearn-ivf-flat-1"

# Lane py-tail (2026-11-15): the uncalled Python twins of the native IVF
# owner (`_int_param`, `_extension`, `_metric_code`, `_entry`, `_is_built`,
# `_materialize_list_data`, `_resident_key`, `_resident_handle`,
# `_release_resident`, `_INDEX_ARRAYS`) are deleted; bindings/
# neighbors_ann_native_door.mojo owns them. The frozen test oracle keeps its
# copies (tests/_legacy_neighbors_ann.py).


class IVFIndex(NumericModeMixin):
    """Approximate nearest-neighbor index with inverted lists (IVF-Flat).

    Follows cuVS's ``ivf_flat``. `fit` trains a k-means coarse quantizer that
    splits the rows into `n_lists` lists and stores the rows uncompressed,
    grouped by list. `search` scans the `n_probes` lists nearest each query
    and returns exact distances to the rows in those lists, so recall depends
    only on `n_probes`. Results are reproducible. On a GPU the fitted index
    stays on the device between searches; each search uploads only its
    queries. `IVFFlat` is another name for this class.

    Parameters
    ----------
    n_lists : int
        Number of inverted lists (k-means clusters). Must be at least 1.
    n_probes : int
        Number of lists scanned per query. Required, with no default; a value
        greater than `n_lists` raises an error rather than being clamped.
    n_neighbors : int, default 8
        Number of neighbors `search` returns per query.
    kmeans_n_iters : int, default 20
        k-means iterations for the coarse quantizer.
    metric : {'sqeuclidean', 'euclidean'}, default 'sqeuclidean'
        'sqeuclidean' (cuVS ``L2Expanded``) returns squared Euclidean
        distances; 'euclidean' (cuVS ``L2SqrtExpanded``) returns their square
        roots. 'l2_expanded' is accepted for 'sqeuclidean', and
        'l2_sqrt_expanded' and 'l2' for 'euclidean'. The metric is fixed when
        the index is built: on one index the ids are the same under both, but
        the k-means quantizer trains differently under each, so two indexes
        built with different metrics can return different neighbors when
        ``n_probes < n_lists``.
    random_state : int, default 0
        Seed for the k-means initialization.
    numeric_mode : str or None, default None
        Numeric mode for this estimator; None uses the package default set
        with `mojolearn.set_numeric_mode`.

    Attributes
    ----------
    centers_ : ndarray of shape (n_lists, n_features), float32
        Coarse quantizer centers.
    center_norms_ : ndarray of shape (n_lists,), float32
        Squared norm of each center.
    list_offsets_ : ndarray of shape (n_lists + 1,), int32
        Start of each list in `list_indices_` and `list_data_`.
    list_indices_ : ndarray of shape (``n_rows_``,), int32
        Original row ids, grouped by list and ascending within each list.
    list_data_ : ndarray of shape (``n_rows_``, n_features), float32
        The indexed rows, in the order of `list_indices_`.
    n_features_in_ : int
        Number of features seen during `fit`.
    ``n_rows_`` : int
        Number of indexed rows, including rows added by `extend`.
    n_lists_ : int
        The fitted value of `n_lists`.
    metric_code_ : int
        The metric the index was built under: 0 for 'sqeuclidean', 1 for
        'euclidean'.
    n_candidates_ : ndarray of shape (n_queries,), int32
        Set by `search`: how many indexed rows each query scanned.
    extend_labels_ : ndarray of shape (n_new,), int32
        Set by `extend`: the list each new row joined.

    Raises
    ------
    TypeError
        If an integer parameter is not an int.
    ValueError
        If `n_lists` is less than 1 or `metric` is unknown.

    See Also
    --------
    IVFPQIndex, IVFSQIndex, IVFRaBitQIndex : Compressed IVF indexes.
    CagraIndex : Graph-based index.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> X = np.random.default_rng(0).random((1000, 8), dtype=np.float32)
    >>> index = mojolearn.IVFIndex(n_lists=16, n_probes=4, n_neighbors=5).fit(X)
    >>> distances, indices = index.search(X[:10])
    >>> indices.shape
    (10, 5)
    """

    _BINDING = "_mojolearn_ivf"

    #: This class takes `device=`: its doors take every compiled module from the
    #: estimator's device route, and the check builds its other side as the same
    #: estimator on the other device, in this process (`_check_both.on_device`).
    _mojolearn_device = True

    def __init__(self, n_lists, n_probes, n_neighbors=8, kmeans_n_iters=20, metric="sqeuclidean", random_state=0, *, device=None):
        self.n_lists = n_lists
        self.n_probes = n_probes
        self.n_neighbors = n_neighbors
        self.kmeans_n_iters = kmeans_n_iters
        self.metric = metric
        self.random_state = random_state
        self.device = device

    # On a GPU binding with `ivf_flat_build_resident` the index stays on the
    # device: the four small arrays are written here, the list vectors stay in
    # the binding's resident handle that `search` names, and `list_data_` is
    # made on first read. On a CPU-only install fit refuses outside the
    # internal reference context.
    @_native_query_method
    def fit(self, X, y=None):
        """Build the index from `X`.

        Building needs a GPU install; on a CPU-only install, load a saved
        index instead.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Rows to index, converted to float32.
        y : None
            Ignored.

        Returns
        -------
        self : IVFIndex
            The fitted index.
        """
        return _FAMILY(self, "family_xn_ann_ivf_fit", (None, X, y), _FAMILY_CONTEXT)

    # -- the resident index (lane/py-dn-ann, 2026-09-28; ivf/resident.mojo,
    # the closure of DEVIATION 1804) --

    # No `__del__`: the device index is a native member state whose owner
    # object (in `_resident`) releases it when the last holder drops it.

    def __getstate__(self):
        """A pickle or a deepcopy carries no handle: the integer means
        something only in the process and registry that minted it. A resident
        build's list vectors are exported first, so the copy carries them."""
        return _NATIVE_QUERY(self, "getstate", (), _QUERY_CONTEXT)

    # filter: cuVS's sample filter, applied to the merged candidates of the
    # probed lists before any distance (DEVIATION 5863); a short query is
    # short-filled in Mojo (their kOutOfBoundsRecord, DEVIATION 1794 lifted).
    @_native_query_method
    def search(self, queries, filter=None):
        """Find the nearest indexed rows of each query within the probed lists.

        Parameters
        ----------
        queries : array-like of shape (n_queries, n_features)
            Query rows, converted to float32.
        filter : array-like of bool, shape (``n_rows_``,), optional
            One flag per indexed row, by original row id; a row flagged False
            is never scored, returned or counted in `n_candidates_` (cuVS's
            sample filter, applied before any distance is computed).

        Returns
        -------
        distances : ndarray of shape (n_queries, n_neighbors), float32
            Distances under `metric`, ascending.
        indices : ndarray of shape (n_queries, n_neighbors), int32
            Original row ids of the neighbors. A query whose probed lists hold
            (after filtering) fewer than `n_neighbors` rows is padded with
            distance ``inf`` and id ``-1`` after its
            ``min(n_neighbors, n_candidates_[i])`` real neighbors.

        Raises
        ------
        ValueError
            If the index is not fitted or loaded, the queries have a different
            number of features, `metric` no longer names the metric the index
            was built under, or `filter` has the wrong shape or dtype.
        """
        return _NATIVE_QUERY(self, "search", (queries, filter), _QUERY_CONTEXT)

    # -- extend (lane/inference-embedding-ivf-cholesky stage 2, 2026-09-15) --

    # Reference: cuVS `ivf_flat::extend` with `adaptive_centers = false`
    # (`ivf_flat_build.cuh:180-345`). Caller-supplied ids are not a parameter
    # because an arbitrary id would need a merge to keep every list ascending
    # in its carried ids (DEVIATION 1783). On a CPU-only install
    # `_mojolearn_ivf_search_host` carries it.
    @_native_query_method
    def extend(self, X):
        """Add the rows of `X` to the built index.

        Follows cuVS's ``ivf_flat::extend`` with ``adaptive_centers=False``:
        each new row joins the list of its nearest center (an exact tie goes
        to the lower list id), and the centers do not move. The new rows take
        the ids ``n_rows_, ``n_rows_`` + 1, ...`` in the order given; unlike cuVS,
        custom ids are not accepted. Extending by a set of rows in one call
        or in several calls, in the same order, gives the same index. Works
        on a CPU-only install, since it trains nothing.

        Parameters
        ----------
        X : array-like of shape (n_new, n_features)
            Rows to add, converted to float32.

        Returns
        -------
        self : IVFIndex
            The extended index. `extend_labels_` holds the list each new row
            joined.

        Raises
        ------
        ValueError
            If the index is not fitted or loaded, `X` has a different number
            of features, or `metric` no longer names the metric the index was
            built under.
        """
        return _NATIVE_QUERY(self, "extend", (X,), _QUERY_CONTEXT)

    def _clone(self):
        """A new instance holding copies of this index's arrays (cuVS
        `ivf_flat::clone`'s role), so an extend on it leaves this one as it
        was. One native operation (`_ivf_clone` in
        bindings/neighbor_query_native_door.mojo): stamped admission, one memcpy
        per array, no hooked attribute reads."""
        return _NATIVE_QUERY(self, "clone", (), _QUERY_CONTEXT)

    # -- saved indexes (lane/inference-embedding-ivf-cholesky, 2026-09-15) --

    # npz layout: the five index arrays as `fit` left them, `meta` `<i8`
    # [n_rows, dim, n_lists, metric, n_probes, n_neighbors, kmeans_n_iters,
    # random_state] and the tier; format tag `mojolearn-ivf-flat-1`.
    # save and load are one native call each: the schema below the class
    # (a resident build's `list_data_`, held only on the device, is exported
    # into the file by the binding's ivf_flat_index_export, leaving the
    # index unchanged) and bindings/host_archive_native_door.mojo
    # `host_archive_ivf`, as HostIVFIndex loads.
    def save(self, path):
        """Write the built index to `path` as an ``.npz`` file.

        The file holds the index arrays, the parameters and the numeric mode.
        Reload it with `load`; a loaded index searches without rebuilding,
        including on a CPU-only install.

        Parameters
        ----------
        path : str or path-like
            Destination file.

        Returns
        -------
        path : str or path-like
            The path written.

        Raises
        ------
        RuntimeError
            If the index has not been fitted.
        """
        return _ARCHIVE(self, "archive_save", (path,), _ARCHIVE_CONTEXT)

    # The layout itself is admitted by the binding
    # (`ivf_validate_index_arrays`) at the first search.
    @classmethod
    @_native_query_method
    def load(cls, path, *, device=None):
        """Load an index written by `save`.

        Every array's dtype and shape is checked on load; the list layout is
        checked at the first search.

        Parameters
        ----------
        path : str or path-like
            File written by `save`.
        device : {None, 'gpu', 'cpu'}, default None
            Where the loaded model runs, as the constructor's `device`. None
            uses this installation's device, 'cpu' runs on the CPU and 'gpu'
            requires a GPU installation. Other values raise ValueError.

        Returns
        -------
        index : IVFIndex
            A fitted index, ready to `search` or `extend`.

        Raises
        ------
        ValueError
            If the file was saved by another class or its contents do not
            match the IVF-Flat layout.
        """
        return _ARCHIVE(cls, "host_archive_load", (path, device), _ARCHIVE_CONTEXT)


def _ivf_param(name):
    return ("strict", name, "TypeError", f"mojolearn IVFIndex: {name} must be an int, got {{type}}")


# The saved index (the 0.8.55 members, in order), written natively.
_native_archive_bridge.register(IVFIndex, _IVF_FORMAT, (
    ("need_either", "list_data_", "_device_list_data", "RuntimeError", "mojolearn IVFIndex: call fit before save"),
    *_native_archive_bridge.head(_IVF_FORMAT),
    ("i8", "meta", (("int", "n_rows_"), ("int", "n_features_in_"), ("int", "n_lists_"), ("int", "metric_code_"),
                    _ivf_param("n_probes"), _ivf_param("n_neighbors"), _ivf_param("kmeans_n_iters"),
                    _ivf_param("random_state"))),
    ("array", "centers", "centers_"),
    ("array", "center_norms", "center_norms_"),
    ("array", "list_offsets", "list_offsets_"),
    ("array", "list_indices", "list_indices_"),
    ("device_array", "list_data", "list_data_", "_device_list_data", "ivf_flat_index_export",
     (("int", "n_rows_"), ("int", "n_features_in_")), "<f4", "RuntimeError",
     "mojolearn IVFIndex: the resident index was released before its list data was read"),
), native="ivf")  # `save` runs core/native_archive_writer.mojo `native_archive_ivf_members` over these steps
# The device index is a neighbors member state whose owner sits in `_resident`
# (bindings/ivf_held_door.mojo): it is released when the last holder of that
# owner lets it go, with no finalizer of this class (lane IVF, wave 6; the
# native finalizer through `ivf_flat_index_release` was registered here).


# Import-time connection; native operations select the estimator's device
# binding. Connected before the query owner below, which gives each connected
# module its query alias. `_mojolearn` (and the "base" query group): the image
# whose neighbors member holds the resident index as a state (THE IVF STATE,
# bindings/ivf_held_door.mojo; its member entry is resolved through that
# image's route, bindings/neighbors_ann_native_door.mojo `ivf_member_plan`).
# Connected here, at import, so `IVFIndex` alone needs no other module's
# import (before audit AIVF, wave 6: only neighbors.py connected it, and an
# IVFIndex fit or first search on a GPU, or any search after `device="cpu"`,
# refused unless that module had been imported first).
_native_family_bridge.connect_bindings("_mojolearn_ivf", "_mojolearn")

from ._native_neighbor_queries import connect as _connect_queries
_NATIVE_QUERY, _QUERY_CONTEXT = _connect_queries(
    {IVFIndex: "ivf"}, _FAMILY_CONTEXT, _ARCHIVE_CONTEXT, ("ivf", "base"))

IVFFlat = IVFIndex

__all__ = ["IVFIndex", "IVFFlat"]
