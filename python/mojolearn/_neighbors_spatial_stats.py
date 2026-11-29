# SPDX-License-Identifier: Apache-2.0
"""spatial_autocorr (bindings/neighbors_spatial_native_door.mojo through the family owner).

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
    normality variance (Cliff and Ord, as esda); Squidpy reports Moran's
    there. The permutations are the package's own counter-based draws, so
    their p-values do not match Squidpy's draws, only their distribution.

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


# glue: once at import. The neighbors door holds these functions' public
# names; imported first, this module imports it, and it imports every
# neighbors algorithm module (this one included).
from . import _expansion_neighbors  # noqa: E402,F401
