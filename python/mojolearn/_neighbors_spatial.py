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
    """Spatial neighbor graph of points in the plane or in space.

    Follows Squidpy's ``gr.spatial_neighbors`` and returns the two graphs it
    stores, the connectivities (``obsp['spatial_connectivities']``) and the
    distances (``obsp['spatial_distances']``). For generic coordinates the
    graph is one of:

    - ``delaunay=True``: the Delaunay graph. Two points are joined when some
      circle (in space, some sphere) through both has every other point
      outside it. For points in general position these are the edges of the
      Delaunay triangulation (tetrahedralization in space); four or more
      points on one circle (a square grid, for example) are joined only
      around the circle, never across it, and five or more on one sphere (the
      corners of a cube, for example) only along the faces' edges, never
      across a face or through the inside, so the graph is the same whatever
      the order of the points. Collinear points in the plane give the path
      through them. The geometric tests are exact.
    - ``radius`` given: every other point within the radius (inclusive).
    - otherwise: the ``n_neighs`` nearest other points of every point (ties
      to the lower index), so the graph is directed.

    For grid coordinates (``coord_type='grid'``, the spot arrays of Visium
    and similar platforms) the base graph is the ``n_neighs`` nearest
    neighbors of every spot without those farther than 1.3 times the median
    neighbor distance (Squidpy's ``neigh_correct``: 6 for a hexagonal
    array, 4 or 8 for a square one), or the Delaunay graph with
    ``delaunay=True``. Each spot is then joined to every spot within
    ``n_rings`` steps along the base graph; its distance is the number of
    steps (the ring), its connectivity 1.

    In `identical` mode both graphs are the same bits on every device.

    Parameters
    ----------
    coords : array-like of shape (n_points, 2) or (n_points, 3)
        Point coordinates, converted to float32; must be finite. Three
        columns (x, y, z) build the graph in space.
    coord_type : {None, 'generic', 'grid'}, default None
        Coordinate type. None is 'generic' (Squidpy chooses 'grid' only when
        an AnnData carries a spatial image entry, which an array does not);
        pass 'grid' for spot arrays.
    n_neighs : int, default 6
        Neighbors per point of the k-nearest-neighbor graph (with
        ``coord_type='grid'``, of the base graph), in ``[1, n_points - 1]``.
    radius : float, pair of floats or None, default None
        A float builds the radius graph (with ``delaunay=True`` it is not
        used, as in Squidpy). A pair ``(low, high)`` builds the
        radius graph of ``high`` (or, with ``delaunay=True``, the Delaunay
        graph) and then removes every edge whose distance is below ``low``
        or above ``high``. Values must be finite and not negative. As in
        Squidpy it has no effect with ``coord_type='grid'``.
    delaunay : bool, default False
        Build the Delaunay graph (with ``coord_type='grid'``, use it as the
        base graph of the rings).
    n_rings : int, default 1
        Rings of a grid: every spot within this many steps of the base
        graph is a neighbor; at least 1. Must be 1 for generic coordinates.
    percentile : float or None, default None
        Remove every edge whose distance is above this percentile (in
        ``[0, 100]``, numpy's linear method) of the stored distances. As
        Squidpy's ``np.percentile(Dst.data, percentile)``, the stored
        distances count a zero for each point's diagonal (Squidpy stores it
        explicitly) and for each edge the radius pair removed. As in
        Squidpy it has no effect with ``coord_type='grid'``.
    transform : {None, 'spectral', 'cosine'}, default None
        'spectral' scales each connectivity ``a_ij`` to
        ``a_ij / sqrt(c_i c_j)`` with ``c_j`` the sum of column ``j``
        (Squidpy's ``1 / sqrt(a.sum(axis=0))`` on both sides); for the
        symmetric Delaunay and radius graphs the column sums are the row
        sums. 'cosine' replaces the connectivities by the cosine similarity
        of their rows (scikit-learn's ``cosine_similarity``): an entry for
        every two points whose rows share a column, weighted by the shared
        count over ``sqrt(d_i d_j)`` with ``d`` the row sizes, in float32.
        The distances are not transformed.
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
        The euclidean distances of the same edges (with
        ``coord_type='grid'``, their ring numbers), in the same form,
        without the diagonal and without zero distances.

    Raises
    ------
    ValueError
        If a parameter is out of range, `coords` is not finite, or
        ``delaunay=True`` and two points have the same coordinates, or
        ``delaunay=True`` with three columns and every point on one plane
        (pass two coordinates in that plane instead).
    TypeError
        If a parameter has the wrong type.
    NotImplementedError
        For coordinates with other than two or three columns.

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
    >>> gx, gy = np.meshgrid(np.arange(20), np.arange(20))
    >>> spots = np.stack([gx.ravel(), gy.ravel()], axis=1).astype(np.float32)
    >>> ring2, hops = mojolearn.spatial_neighbors(spots, coord_type="grid", n_neighs=4, n_rings=2)
    >>> int(ring2.indptr[211] - ring2.indptr[210])
    12
    >>> cube = np.stack(np.meshgrid(*[np.arange(3)] * 3), axis=-1).reshape(-1, 3).astype(np.float32)
    >>> conn3, dist3 = mojolearn.spatial_neighbors(cube, delaunay=True)
    >>> int(conn3.indptr[-1])  # the 54 edges of the 3 x 3 x 3 lattice, both directions
    108
    """
    return _NATIVE(None, _OP.family_xn_spatial_neighbors,
                   (numeric_mode, coords, coord_type, n_neighs, radius, delaunay, n_rings, percentile, transform,
                    set_diag, device), _NATIVE_CONTEXT)


# glue: once at import. The neighbors door holds this function's public name;
# imported first, this module imports it, and it imports every neighbors
# algorithm module (this one included).
from . import _expansion_neighbors  # noqa: E402,F401
