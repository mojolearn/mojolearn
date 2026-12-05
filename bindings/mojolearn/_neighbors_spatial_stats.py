# SPDX-License-Identifier: Apache-2.0
"""spatial_autocorr, ripley, nhood_enrichment, co_occurrence (bindings/neighbors_spatial_native_door.mojo
through the family owner).

Its public names are held by `_expansion_neighbors.py`, which imports this
module; `_neighbors_common.py` holds the family owner.
"""
from ._neighbors_common import _NATIVE, _NATIVE_CONTEXT, _OP


# ====================================================================== spatial autocorrelation
# Reference: Squidpy `gr.spatial_autocorr` (squidpy/gr/_ppatterns.py) and esda
# `Moran` / `Geary` for the moments. One native call
# (x_neighbors/spatial_autocorr.mojo `sa_drive` on the device or the CPU column).
def spatial_autocorr(X, connectivities, *, genes=None, mode="moran", transformation=True, n_perms=None,
                     two_tailed=False, corr_method="fdr_bh", seed=None, alternative=None, n_jobs=None,
                     backend="loky", show_progress_bar=True, numeric_mode=None, device=None):
    """Global spatial autocorrelation of every feature: Moran's I or Geary's C.

    Follows Squidpy's ``gr.spatial_autocorr``, with the values and the
    spatial graph passed directly: ``X`` holds one row per cell and one
    column per feature (``adata.X``) and ``connectivities`` is the cell graph
    (``adata.obsp['spatial_connectivities']``, for example the first result
    of :func:`spatial_neighbors`). With ``z`` the centred values of a feature
    and ``w`` the graph weights,

    - Moran's I is ``n / S0 * sum_ij w_ij z_i z_j / sum_i z_i**2``, about
      ``-1 / (n - 1)`` for no autocorrelation and larger for similar
      neighbours;
    - Geary's C is ``(n - 1) * sum_ij w_ij (z_i - z_j)**2 / (2 S0 sum_i z_i**2)``,
      about 1 for no autocorrelation and smaller for similar neighbours,

    with ``S0`` the sum of the weights. The p-values come from the normal
    approximation under the normality and the randomisation assumptions
    (Cliff and Ord, as esda computes them) and, with ``n_perms``, from
    permutations of the cells. In `identical` mode every result is the same
    bits on every device.

    Parameters
    ----------
    X : array-like or SciPy sparse matrix of shape (n_cells, n_features)
        Feature values, converted to float32.
    connectivities : CSR graph, SciPy sparse matrix, (indptr, indices, n) tuple or dense array of shape (n_cells, n_cells)
        Spatial graph. Its rows must hold sorted column indices without
        repeats (SciPy's canonical form; ``g.sum_duplicates()`` makes it).
        The tuple form gives every edge weight 1.
    genes : sequence of int or None, default None
        Columns of ``X`` to test; None tests every column.
    mode : {'moran', 'geary'}, default 'moran'
        The statistic.
    transformation : bool, default True
        Divide each row's weights by the sum of their absolute values
        (rows that sum to 0 are left as they are), as Squidpy does.
    n_perms : int or None, default None
        Number of permutations of the cells for the permutation p-values;
        None computes none.
    two_tailed : bool, default False
        Double the normal-approximation p-values (``pval_norm``,
        ``pval_rand``), as Squidpy does.
    corr_method : {'fdr_bh', 'bonferroni'} or None, default 'fdr_bh'
        Multiple-testing correction applied to every p-value column, added
        as ``<column>_<corr_method>``. None adds no column. A NaN p-value
        keeps a NaN adjusted value.
    seed : int or None, default None
        Seed of the permutations. None is seed 0, so a call without a seed is
        reproducible.
    alternative : {'two-sided', 'greater', 'less'} or None, default None
        None uses Squidpy's rule: the normal p-values take the tail on the
        statistic's side, and ``pval_sim`` is ``(min(k, n_perms - k) + 1) /
        (n_perms + 1)`` with ``k`` the permutations at least the observed
        value. A string tests that alternative for every p-value (the
        permutation p-value as SciPy's ``permutation_test`` counts it).
        It cannot be combined with ``two_tailed=True``.
    n_jobs, backend, show_progress_bar
        Accepted for compatibility with Squidpy and have no effect: the
        computation always uses the whole device and shows no progress bar.
    numeric_mode : {'identical', 'fast'} or None, default None
        Numeric mode for the call. None uses the process default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device,
        'cpu' runs on the CPU and 'gpu' requires a GPU installation.

    Returns
    -------
    result : dict
        Squidpy's columns, each a float32 array with one entry per tested
        feature, the features sorted by the statistic (descending for
        Moran, ascending for Geary, NaN last, a tie to the lower column):
        ``"genes"`` (int32, the column of ``X`` of each row), ``"I"`` or
        ``"C"``, ``"pval_norm"``, ``"var_norm"``; with ``n_perms``
        ``"pval_z_sim"``, ``"pval_sim"``, ``"var_sim"``; then esda's
        randomisation ``"pval_rand"``, ``"var_rand"``; then the corrected
        columns.

    Notes
    -----
    Computations are in float32. ``var_norm`` of Geary's C is Geary's own
    normality variance (Cliff and Ord, as esda and Squidpy compute it).
    ``pval_z_sim`` divides by the permutations' standard deviation and
    ``var_sim`` is their variance, both over ``n_perms`` (as NumPy's
    ``std`` and ``var``). The permutations are the package's own
    counter-based draws, so their p-values do not match Squidpy's draws,
    only their distribution.

    Raises
    ------
    ValueError
        If a parameter is out of range, the graph and ``X`` disagree on the
        number of cells, or a graph row is not canonical.
    TypeError
        If a parameter has the wrong type.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> xy = rng.random((500, 2), dtype=np.float32)
    >>> X = np.stack([xy[:, 0], rng.random(500, dtype=np.float32)], axis=1)
    >>> conn, _ = mojolearn.spatial_neighbors(xy, n_neighs=6)
    >>> res = mojolearn.spatial_autocorr(X, conn, n_perms=100, seed=1)
    >>> int(res["genes"][0])
    0
    """
    return _NATIVE(None, _OP.family_xn_spatial_autocorr,
                   (numeric_mode, X, connectivities, genes, mode, transformation, n_perms, two_tailed, corr_method,
                    seed, alternative, n_jobs, backend, show_progress_bar, device), _NATIVE_CONTEXT)


# ====================================================================== Ripley's functions
# Reference: Squidpy `gr.ripley` (squidpy/gr/_ripley.py); spatstat `Kest` for
# the edge corrections. One native call (x_neighbors/spatial_ripley.mojo).
def ripley(coords, clusters, *, mode="F", metric="euclidean", n_neigh=2, n_simulations=100, n_observations=1000,
           max_dist=None, n_steps=50, seed=None, support=None, area=None, edge_correction=None, window=None,
           numeric_mode=None, device=None):
    """Ripley's F, G, K or L function of each cluster, with simulations under complete spatial randomness.

    Follows Squidpy's ``gr.ripley``, with the coordinates
    (``adata.obsm['spatial']``) and the cluster labels (``adata.obs[cluster_key]``)
    passed directly. For each cluster and each radius ``r`` of the support:

    - ``'F'``, the empty-space function: the fraction of the distances from
      ``n_observations`` random points of the window to their ``n_neigh``
      nearest cluster points that are below ``r`` (Squidpy's cumulative
      ``np.histogram`` over the radii, whose last bin also takes ``r``
      itself), 0 at the first radius;
    - ``'G'``, the nearest-neighbour function: the same for the distances from
      the cells outside the cluster to their ``n_neigh`` nearest cluster points;
    - ``'K'`` and ``'L'``: Ripley's K function and ``L = sqrt(K / pi)``. With
      ``edge_correction=None`` it is Squidpy's estimator, ``2 * pairs(d <= r) / N
      / (N / area)`` with ``N`` the number of cells; with a correction it is
      spatstat's ``Kest``, ``area / (n (n - 1)) * sum of the pair weights with
      d <= r`` over the cluster's ``n`` points.

    Each simulation draws ``n_observations`` uniform points in the window and
    computes the same function (``F``, ``G`` with one neighbour, as Squidpy).
    The p-values are ``min(p, 1 - p)`` with ``p = (1 + simulations at least the
    observed value) / (n_simulations + 1)``. In `identical` mode every result
    is the same bits on every device.

    Parameters
    ----------
    coords : array-like of shape (n_cells, 2)
        Cell coordinates, converted to float32; must be finite.
    clusters : array-like of shape (n_cells,)
        Cluster label of every cell.
    mode : {'F', 'G', 'K', 'L'}, default 'F'
        The function.
    metric : {'euclidean'}, default 'euclidean'
        Distance; only the euclidean distance is supported.
    n_neigh : int, default 2
        Neighbours of each query point for ``'F'`` and ``'G'``; every
        cluster must hold at least this many cells.
    n_simulations : int, default 100
        Number of simulations.
    n_observations : int, default 1000
        Random points per simulation (and of ``'F'``'s sample).
    max_dist : float or None, default None
        Largest radius; None is ``sqrt(area / 2)``, as Squidpy.
    n_steps : int, default 50
        Number of radii from 0 to ``max_dist``.
    seed : int or None, default None
        Seed of the random points (Squidpy's ``rng``). None is seed 0. Each
        simulation has its own draw, as Squidpy's spawned generators; one
        sample of random points serves ``'F'`` for every cluster and its
        simulations (Squidpy draws one per cluster).
    support : array-like or None, default None
        The radii, non-negative and non-decreasing; replaces ``max_dist``
        and ``n_steps``.
    area : float or None, default None
        Area of the intensity; None is the window's area.
    edge_correction : {None, 'none', 'border', 'isotropic', 'translation'}, default None
        For ``'K'`` and ``'L'``: None is Squidpy's estimator; the strings are
        spatstat's corrections ('isotropic' and 'translation' need a
        rectangular window, 'isotropic' radii within half its shorter side).
    window : {'convex_hull', 'bbox'}, tuple (xmin, xmax, ymin, ymax) or None, default None
        Study window: the convex hull of the cells (None, Squidpy's), their
        bounding box, or a given rectangle.
    numeric_mode : {'identical', 'fast'} or None, default None
        Numeric mode for the call. None uses the process default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device,
        'cpu' runs on the CPU and 'gpu' requires a GPU installation.

    Returns
    -------
    result : dict
        Squidpy's keys, its long tables as arrays: ``"<mode>_stat"``, float32
        of shape (n_clusters, n_steps), one row per cluster in the order of
        ``"clusters"`` (the sorted labels); ``"sims_stat"``, float32 of shape
        (n_simulations, n_steps); ``"bins"``, the radii; ``"pvalues"``, float32
        of shape (n_clusters, n_steps); ``"clusters"``; ``"area"``, the
        window's area used for the intensity.

    Raises
    ------
    ValueError
        If a parameter is out of range, a cluster holds fewer than
        ``n_neigh`` cells, or the points span no area.
    TypeError
        If a parameter has the wrong type.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> xy = rng.random((400, 2), dtype=np.float32)
    >>> res = mojolearn.ripley(xy, rng.integers(0, 2, 400), mode="L", n_simulations=20, seed=1)
    >>> res["L_stat"].shape
    (2, 50)
    """
    return _NATIVE(None, _OP.family_xn_spatial_ripley,
                   (numeric_mode, coords, clusters, mode, metric, n_neigh, n_simulations, n_observations, max_dist,
                    n_steps, seed, support, area, edge_correction, window, device), _NATIVE_CONTEXT)


# ====================================================================== neighbourhood enrichment
# Reference: Squidpy `gr.nhood_enrichment` (squidpy/gr/_nhood.py). One native
# call (x_neighbors/spatial_nhood.mojo `nh_drive`).
def nhood_enrichment(clusters, connectivities, *, libraries=None, n_perms=1000, numba_parallel=False, seed=None,
                     n_jobs=None, backend="loky", show_progress_bar=True, normalization="none", min_cell_count=0,
                     handle_nan="keep", numeric_mode=None, device=None):
    """Neighbourhood enrichment of cluster pairs on a spatial graph.

    Follows Squidpy's ``gr.nhood_enrichment``: ``count[i, j]`` is the number
    of graph edges from a cell of cluster ``i`` to a cell of cluster ``j``
    (every stored entry counts once, so a stored zero or a repeated entry
    counts too: Squidpy first merges repeats and drops zeros, so pass a
    canonical graph, ``g.sum_duplicates(); g.eliminate_zeros()``, for its
    counts), and the z-score compares it with the
    counts after ``n_perms`` random permutations of the labels:
    ``(count - mean) / std``. In `identical` mode both results are the same
    bits on every device.

    Parameters
    ----------
    clusters : array-like of shape (n_cells,)
        Cluster label of every cell.
    connectivities : CSR graph, SciPy sparse matrix, (indptr, indices, n) tuple or dense array of shape (n_cells, n_cells)
        Spatial graph, for example the first result of
        :func:`spatial_neighbors`.
    libraries : array-like of shape (n_cells,) or None, default None
        Library (sample) label of every cell; the labels are then permuted
        within each library (Squidpy's ``library_key``).
    n_perms : int, default 1000
        Number of permutations.
    numba_parallel, n_jobs, backend, show_progress_bar
        Accepted for compatibility with Squidpy and have no effect: the
        computation always uses the whole device.
    seed : int or None, default None
        Seed of the permutations. None is seed 0.
    normalization : {'none', 'total'}, default 'none'
        Squidpy's normalization of the counts. ``'total'`` divides each
        count by its index cluster's size, which the permutations keep, so
        the z-scores (and the returned raw counts) are those of ``'none'``.
        Squidpy's ``'conditional'`` raises ValueError.
    min_cell_count : int, default 0
        Only 0, every cluster kept; Squidpy's dropping of small clusters
        raises ValueError for a larger value.
    handle_nan : {'keep', 'zero'}, default 'keep'
        A z-score the permutations leave undefined (their standard
        deviation is 0) is NaN; ``'zero'`` returns 0 there, as Squidpy.
    numeric_mode : {'identical', 'fast'} or None, default None
        Numeric mode for the call. None uses the process default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device,
        'cpu' runs on the CPU and 'gpu' requires a GPU installation.

    Returns
    -------
    zscore : ndarray of shape (n_clusters, n_clusters)
        float32 z-scores, rows and columns in the order of the sorted labels;
        NaN where the permutations' standard deviation is 0 (Squidpy's).
    count : ndarray of shape (n_clusters, n_clusters)
        int32 edge counts (Squidpy stores them as uint32).

    Raises
    ------
    ValueError
        If a parameter is out of range or the labels and the graph disagree
        on the number of cells.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> xy = rng.random((300, 2), dtype=np.float32)
    >>> conn, _ = mojolearn.spatial_neighbors(xy, n_neighs=6)
    >>> z, count = mojolearn.nhood_enrichment((xy[:, 0] > 0.5).astype(int), conn, n_perms=100, seed=0)
    >>> z.shape
    (2, 2)
    """
    return _NATIVE(None, _OP.family_xn_spatial_nhood_enrichment,
                   (numeric_mode, clusters, connectivities, libraries, n_perms, numba_parallel, seed, n_jobs,
                    backend, show_progress_bar, device, normalization, min_cell_count, handle_nan), _NATIVE_CONTEXT)


# ====================================================================== co-occurrence
# Reference: Squidpy `gr.co_occurrence` (squidpy/gr/_ppatterns.py). One native
# call (x_neighbors/spatial_nhood.mojo `co_drive`).
def co_occurrence(coords, clusters, *, interval=50, n_splits=None, n_jobs=None, backend="loky",
                  show_progress_bar=True, numeric_mode=None, device=None):
    """Co-occurrence score of cluster pairs as a function of distance.

    Follows Squidpy's ``gr.co_occurrence``: for each threshold ``d`` of the
    interval after the first, over every ordered pair of two cells (a cell
    is not paired with itself) at distance at most ``d``, the score of
    clusters ``i`` and ``j`` is ``p(i, j) / (p(i) p(j))`` with ``p(i, j)``
    the fraction of those pairs joining ``i`` and ``j`` and ``p(i)`` its row
    sum, and 0 where ``p(i)`` or ``p(j)`` is 0, as Squidpy's. In
    `identical` mode both results are the same bits on every device.

    Parameters
    ----------
    coords : array-like of shape (n_cells, 2)
        Cell coordinates, converted to float32; must be finite.
    clusters : array-like of shape (n_cells,)
        Cluster label of every cell.
    interval : int or array-like, default 50
        Number of thresholds from Squidpy's smallest to largest distance
        (the distance of the two cells of smallest ``x + y``, half the
        distance of the cells of smallest and largest ``x + y``), or the
        thresholds themselves (sorted first).
    n_splits : int or None, default None
        None or 1: the score over all pairs. The pairs are counted without
        an n x n matrix, so the data are never split. Squidpy splits the
        cells into ``n_splits`` blocks of rows to bound the memory of that
        matrix and returns the average of the scores of the block pairs,
        which is a different statistic from the score over all pairs (each
        block pair's ratio of fractions is computed from its own counts),
        so other values are refused. Squidpy's None picks one block up to
        about 23,000 cells and more above that; here None is always the
        score over all pairs.
    n_jobs, backend, show_progress_bar
        Accepted for compatibility with Squidpy and have no effect.
    numeric_mode : {'identical', 'fast'} or None, default None
        Numeric mode for the call. None uses the process default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device,
        'cpu' runs on the CPU and 'gpu' requires a GPU installation.

    Returns
    -------
    occ : ndarray of shape (n_clusters, n_clusters, len(interval) - 1)
        float32 scores, clusters in the order of the sorted labels.
    interval : ndarray
        float32 thresholds.

    Notes
    -----
    Coordinates, distances and thresholds are float32, as Squidpy's; a pair
    is within a threshold by its rounded distance (Squidpy compares squared
    distances), so a pair on a threshold can count differently. The scores
    are float32 (Squidpy's float64).

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> xy = rng.random((200, 2), dtype=np.float32)
    >>> occ, interval = mojolearn.co_occurrence(xy, rng.integers(0, 3, 200), interval=10)
    >>> occ.shape
    (3, 3, 9)
    """
    return _NATIVE(None, _OP.family_xn_spatial_co_occurrence,
                   (numeric_mode, coords, clusters, interval, n_splits, n_jobs, backend, show_progress_bar, device),
                   _NATIVE_CONTEXT)


# glue: once at import. The neighbors door holds these functions' public
# names; imported first, this module imports it, and it imports every
# neighbors algorithm module (this one included).
from . import _expansion_neighbors  # noqa: E402,F401
