# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""spatial_neighbors (bindings/neighbors_spatial_native_door.mojo through the family owner).

Its public name is held by `_expansion_neighbors.py`, which imports this
module; `_neighbors_common.py` holds the family owner.
"""
from ._neighbors_common import _NATIVE, _NATIVE_CONTEXT, _OP


# ====================================================================== spatial graphs
# Reference: Squidpy `gr.spatial_neighbors` with generic coordinates
# (squidpy/gr/_build.py `_build_connectivity`): the Delaunay, k-nearest-
# neighbor or radius graph, the radius-interval and percentile pruning of
# its distances, the diagonal and the spectral transform. One native call
# (x_neighbors/spatial_par.mojo `sp_drive` on the device or the CPU column).
def spatial_neighbors(coords, *, coord_type=None, n_neighs=6, radius=None, delaunay=False, n_rings=1,
                      percentile=None, transform=None, set_diag=False, numeric_mode=None, device=None):
    """Spatial neighbor graph of points in the plane.

    Follows Squidpy's ``gr.spatial_neighbors`` for generic coordinates and
    returns the two graphs it stores, the connectivities
    (``obsp['spatial_connectivities']``) and the distances
    (``obsp['spatial_distances']``). The graph is one of:

    - ``delaunay=True``: the Delaunay graph. Two points are joined when some
      circle through both has every other point outside it. For points in
      general position these are the edges of the Delaunay triangulation;
      four or more points on one circle (a square grid, for example) are
      joined only around the circle, never across it, so the graph is the
      same whatever the order of the points. Collinear points give the path
      through them. The geometric tests are exact.
    - ``radius`` given: every other point within the radius (inclusive).
    - otherwise: the ``n_neighs`` nearest other points of every point (ties
      to the lower index), so the graph is directed.

    In `identical` mode both graphs are the same bits on every device.

    Parameters
    ----------
    coords : array-like of shape (n_points, 2)
        Point coordinates, converted to float32; must be finite.
    coord_type : {None, 'generic'}, default None
        Coordinate type. None and 'generic' build the graph above. 'grid'
        raises NotImplementedError.
    n_neighs : int, default 6
        Neighbors per point of the k-nearest-neighbor graph, in
        ``[1, n_points - 1]``.
    radius : float, pair of floats or None, default None
        A float builds the radius graph (with ``delaunay=True`` it is not
        used, as in Squidpy). A pair ``(low, high)`` builds the
        radius graph of ``high`` (or, with ``delaunay=True``, the Delaunay
        graph) and then removes every edge whose distance is below ``low``
        or above ``high``. Values must be finite and not negative.
    delaunay : bool, default False
        Build the Delaunay graph.
    n_rings : int, default 1
        Grid rings; must be 1 for generic coordinates.
    percentile : float or None, default None
        Remove every edge whose distance is above this percentile (in
        ``[0, 100]``, numpy's linear method) of the stored distances. As
        Squidpy's ``np.percentile(Dst.data, percentile)``, the stored
        distances count a zero for each point's diagonal (Squidpy stores it
        explicitly) and for each edge the radius pair removed.
    transform : {None, 'spectral'}, default None
        'spectral' scales each connectivity ``a_ij`` to
        ``a_ij / sqrt(c_i c_j)`` with ``c_j`` the sum of column ``j``
        (Squidpy's ``1 / sqrt(a.sum(axis=0))`` on both sides); for the
        symmetric Delaunay and radius graphs the column sums are the row
        sums. 'cosine' raises NotImplementedError.
    set_diag : bool, default False
        Store 1 on the diagonal of the connectivities.
    numeric_mode : {'identical', 'fast'} or None, default None
        Numeric mode for the call. None uses the process default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device,
        'cpu' runs on the CPU and 'gpu' requires a GPU installation.

    Returns
    -------
    connectivities : CSR graph of shape (n_points, n_points)
        A record with the CSR arrays ``indptr`` and ``indices`` (int32) and
        ``data`` (float32), ``shape`` and ``format == "csr"``, columns
        sorted within each row; every graph function of this package takes
        it as it is.
    distances : CSR graph of shape (n_points, n_points)
        The euclidean distances of the same edges, in the same form, without
        the diagonal and without zero distances.

    Raises
    ------
    ValueError
        If a parameter is out of range, `coords` is not finite, or
        ``delaunay=True`` and two points have the same coordinates.
    TypeError
        If a parameter has the wrong type.
    NotImplementedError
        For ``coord_type='grid'``, ``transform='cosine'`` or coordinates
        with other than two columns.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> xy = np.random.default_rng(0).random((1000, 2), dtype=np.float32)
    >>> conn, dist = mojolearn.spatial_neighbors(xy, delaunay=True)
    >>> conn.shape
    (1000, 1000)
    >>> conn6, dist6 = mojolearn.spatial_neighbors(xy, n_neighs=6)
    >>> int(conn6.indptr[1] - conn6.indptr[0])
    6
    """
    return _NATIVE(None, _OP.family_xn_spatial_neighbors,
                   (numeric_mode, coords, coord_type, n_neighs, radius, delaunay, n_rings, percentile, transform,
                    set_diag, device), _NATIVE_CONTEXT)


# glue: once at import. The neighbors door holds this function's public name;
# imported first, this module imports it, and it imports every neighbors
# algorithm module (this one included).
from . import _expansion_neighbors  # noqa: E402,F401
