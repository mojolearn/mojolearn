# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Fingerprint similarity: tanimoto_similarity, minmax_similarity,
fingerprint_distances, fingerprint_kneighbors and
fingerprint_radius_neighbors_graph (x_neighbors/fp_items.mojo through
bindings/fingerprint_native_door.mojo).

Their public names are held by `_expansion_neighbors.py`, which imports this
module; `_neighbors_common.py` holds the family owner.
"""
from ._neighbors_common import _NATIVE, _NATIVE_CONTEXT, _OP

# Reference: scipy.spatial.distance.jaccard on boolean rows (two all-zero
# rows: dissimilarity 0), RDKit DataStructs.TanimotoSimilarity over set bits,
# the MinMax index sum min / sum max on count vectors, scikit-learn
# NearestNeighbors.kneighbors / radius_neighbors_graph for the neighbor
# queries. Each function is one native call: the popcounts, sums, divisions,
# selections and the CSR assembly run in Mojo, the same bits on every device.


def tanimoto_similarity(X, Y=None, *, numeric_mode=None, device=None):
    """Tanimoto similarity of bit-packed fingerprints.

    The Tanimoto (Jaccard) index of two bit vectors is the number of bits set
    in both divided by the number of bits set in either. Rows are packed
    bits, eight to a byte, as ``numpy.packbits(bits, axis=1)`` returns them
    for an RDKit or any other fingerprint matrix; two rows with no bit set
    have similarity 1. The matrix is also the Tanimoto kernel: pass it to
    :class:`SVC` with ``kernel="precomputed"``.

    Parameters
    ----------
    X : array-like of shape (n_samples_X, n_bytes)
        Packed fingerprints as an unsigned (or signed) integer array; uint8
        rows from ``numpy.packbits``, or uint32 / uint64 words holding the
        same bytes. A boolean array with one column per bit gives the same
        result unpacked.
    Y : array-like of shape (n_samples_Y, n_bytes), default None
        Second set of packed fingerprints, with the same number of bytes per
        row as X. None compares X with itself.
    numeric_mode : {'identical', 'fast'} or None, default None
        Numeric mode for the call. None uses the process default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device,
        'cpu' runs on the CPU and 'gpu' requires a GPU installation.

    Returns
    -------
    similarity : ndarray of shape (n_samples_X, n_samples_Y), float32
        ``similarity[i, j]`` is the Tanimoto index of ``X[i]`` and ``Y[j]``.

    Raises
    ------
    TypeError
        If X or Y holds neither integers nor booleans.
    ValueError
        If X and Y have different numbers of bytes per row, or one is empty.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> bits = np.random.default_rng(0).random((100, 2048)) < 0.05
    >>> fps = np.packbits(bits, axis=1)
    >>> K = mojolearn.tanimoto_similarity(fps)
    >>> K.shape
    (100, 100)
    """
    return _NATIVE(None, _OP.family_xn_fp_pairs,
                   (numeric_mode, X, Y, "tanimoto", False, device, "tanimoto_similarity"), _NATIVE_CONTEXT)


def minmax_similarity(X, Y=None, *, numeric_mode=None, device=None):
    """MinMax (generalised Tanimoto) similarity of count fingerprints.

    For two non-negative count vectors the MinMax index is
    ``sum(min(x, y)) / sum(max(x, y))`` over the features; on 0/1 vectors it
    is the Tanimoto index. Two all-zero rows have similarity 1. The matrix is
    a positive semidefinite kernel: pass it to :class:`SVC` with
    ``kernel="precomputed"``.

    Parameters
    ----------
    X : array-like of shape (n_samples_X, n_features)
        Non-negative counts (for example hashed Morgan counts); read as
        float32.
    Y : array-like of shape (n_samples_Y, n_features), default None
        Second set of counts with the same features. None compares X with
        itself.
    numeric_mode : {'identical', 'fast'} or None, default None
        Numeric mode for the call. None uses the process default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device,
        'cpu' runs on the CPU and 'gpu' requires a GPU installation.

    Returns
    -------
    similarity : ndarray of shape (n_samples_X, n_samples_Y), float32

    Raises
    ------
    ValueError
        If a count is negative or not finite, X and Y have different numbers
        of features, or one is empty.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> counts = np.random.default_rng(0).poisson(0.2, size=(50, 1024)).astype(np.float32)
    >>> S = mojolearn.minmax_similarity(counts)
    """
    return _NATIVE(None, _OP.family_xn_fp_pairs,
                   (numeric_mode, X, Y, "minmax", False, device, "minmax_similarity"), _NATIVE_CONTEXT)


def fingerprint_distances(X, Y=None, *, metric="tanimoto", numeric_mode=None, device=None):
    """Pairwise fingerprint distances: one minus the Tanimoto or MinMax index.

    The Tanimoto distance of two bit vectors is the number of bits set in
    exactly one of them divided by the number set in either (scikit-learn's
    ``pairwise_distances(metric="jaccard")`` on boolean rows); the MinMax
    distance is ``sum(max - min) / sum(max)``. Two empty rows have distance 0.

    Parameters
    ----------
    X : array-like of shape (n_samples_X, n_columns)
        Packed bit fingerprints (``metric="tanimoto"``, an integer array as
        for :func:`tanimoto_similarity`) or non-negative counts
        (``metric="minmax"``).
    Y : array-like of shape (n_samples_Y, n_columns), default None
        Second set of fingerprints in the same form. None compares X with
        itself.
    metric : {'tanimoto', 'jaccard', 'minmax'}, default 'tanimoto'
        'jaccard' is another name for 'tanimoto'.
    numeric_mode : {'identical', 'fast'} or None, default None
        Numeric mode for the call. None uses the process default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device,
        'cpu' runs on the CPU and 'gpu' requires a GPU installation.

    Returns
    -------
    distances : ndarray of shape (n_samples_X, n_samples_Y), float32

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> fps = np.packbits(np.random.default_rng(0).random((20, 1024)) < 0.1, axis=1)
    >>> D = mojolearn.fingerprint_distances(fps)
    """
    return _NATIVE(None, _OP.family_xn_fp_pairs,
                   (numeric_mode, X, Y, metric, True, device, "fingerprint_distances"), _NATIVE_CONTEXT)


def fingerprint_kneighbors(X, Y=None, n_neighbors=5, *, metric="tanimoto", return_distance=True,
                           numeric_mode=None, device=None):
    """Nearest fingerprints by Tanimoto or MinMax distance.

    For every row of X, the ``n_neighbors`` rows of Y with the smallest
    distance (see :func:`fingerprint_distances`), nearest first; an equal
    distance lists the lower row index first. With ``Y=None`` the rows of X
    are searched and each row is left out of its own list, as
    ``NearestNeighbors.kneighbors()`` does without arguments.

    Parameters
    ----------
    X : array-like of shape (n_queries, n_columns)
        Query fingerprints: packed bits for 'tanimoto', counts for 'minmax'.
    Y : array-like of shape (n_samples, n_columns), default None
        The fingerprints searched (the library). None searches X itself.
    n_neighbors : int, default 5
        Number of neighbors per query.
    metric : {'tanimoto', 'jaccard', 'minmax'}, default 'tanimoto'
    return_distance : bool, default True
        Return the distances as well as the indices.
    numeric_mode : {'identical', 'fast'} or None, default None
        Numeric mode for the call. None uses the process default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device,
        'cpu' runs on the CPU and 'gpu' requires a GPU installation.

    Returns
    -------
    distances : ndarray of shape (n_queries, n_neighbors), float32
        Only when ``return_distance`` is True.
    indices : ndarray of shape (n_queries, n_neighbors), int64
        Row indices into Y (into X when Y is None).

    Raises
    ------
    ValueError
        If ``n_neighbors`` is below 1 or above the number of rows searched.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> library = np.packbits(rng.random((1000, 2048)) < 0.05, axis=1)
    >>> queries = library[:3]
    >>> dist, idx = mojolearn.fingerprint_kneighbors(queries, library, n_neighbors=10)
    """
    return _NATIVE(None, _OP.family_xn_fp_kneighbors,
                   (numeric_mode, X, Y, n_neighbors, metric, return_distance, device), _NATIVE_CONTEXT)


def fingerprint_radius_neighbors_graph(X, Y=None, radius=0.3, *, metric="tanimoto", numeric_mode=None,
                                       device=None):
    """Fingerprints within a Tanimoto or MinMax distance, as a sparse graph.

    Every pair whose distance (see :func:`fingerprint_distances`) is at most
    ``radius``: a similarity search at threshold ``1 - radius``. With
    ``Y=None`` the rows of X are searched and each row is left out of its own
    row, as ``NearestNeighbors.radius_neighbors_graph()`` does without
    arguments.

    Parameters
    ----------
    X : array-like of shape (n_queries, n_columns)
        Query fingerprints: packed bits for 'tanimoto', counts for 'minmax'.
    Y : array-like of shape (n_samples, n_columns), default None
        The fingerprints searched. None searches X itself.
    radius : float, default 0.3
        Largest distance kept (a Tanimoto similarity of at least 0.7).
    metric : {'tanimoto', 'jaccard', 'minmax'}, default 'tanimoto'
    numeric_mode : {'identical', 'fast'} or None, default None
        Numeric mode for the call. None uses the process default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device,
        'cpu' runs on the CPU and 'gpu' requires a GPU installation.

    Returns
    -------
    graph : CSR graph of shape (n_queries, n_samples)
        A record with the CSR arrays ``indptr`` and ``indices`` (int32) and
        ``data`` (float32 distances), ``shape`` and ``format == "csr"``,
        columns ascending within each row.

    Raises
    ------
    ValueError
        If ``radius`` is negative or NaN.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> fps = np.packbits(np.random.default_rng(0).random((500, 2048)) < 0.05, axis=1)
    >>> G = mojolearn.fingerprint_radius_neighbors_graph(fps, radius=0.6)
    """
    return _NATIVE(None, _OP.family_xn_fp_radius, (numeric_mode, X, Y, radius, metric, device), _NATIVE_CONTEXT)


# glue: once at import. The neighbors door holds these functions' public
# names; imported first, this module imports it, and it imports every
# neighbors algorithm module (this one included).
from . import _expansion_neighbors  # noqa: E402,F401
