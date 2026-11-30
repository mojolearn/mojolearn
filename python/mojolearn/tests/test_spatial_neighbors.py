# SPDX-License-Identifier: Apache-2.0
"""mojolearn.spatial_neighbors at the Python API boundary (lane spatial-1, 2026-11-29): the inputs it admits, its
refusals, its parameters and the two CSR records it returns. The graph's numerical checks are native
(checks/native_tests/x_neighbors_spatial_check.mojo); the values below are hand-checked, no reference is computed."""
import numpy as np
import pytest

import mojolearn

# points 0, 1, 3, 7 on the x axis (hand-checked graphs in the native check)
_LINE = np.array([[0, 0], [1, 0], [3, 0], [7, 0]], np.float32)


def _rows(g):
    ip = np.asarray(g.indptr)
    ix = np.asarray(g.indices)
    return [ix[ip[i]:ip[i + 1]].tolist() for i in range(g.shape[0])]


def test_returns_two_csr_records():
    conn, dist = mojolearn.spatial_neighbors(_LINE, n_neighs=1)
    for g in (conn, dist):
        assert g.format == "csr"
        assert g.shape == (4, 4)
        assert np.asarray(g.indptr).dtype == np.int32
        assert np.asarray(g.indices).dtype == np.int32
        assert np.asarray(g.data).dtype == np.float32
    assert _rows(conn) == [[1], [0], [1], [2]]
    assert np.asarray(conn.data).tolist() == [1.0, 1.0, 1.0, 1.0]
    assert np.asarray(dist.data).tolist() == [1.0, 1.0, 2.0, 4.0]


def test_admits_float64_lists_and_strided_input():
    a = mojolearn.spatial_neighbors(_LINE.astype(np.float64), radius=2.0)[0]
    b = mojolearn.spatial_neighbors(_LINE.tolist(), radius=2.0)[0]
    wide = np.zeros((4, 4), np.float32)
    wide[:, ::2] = _LINE
    c = mojolearn.spatial_neighbors(wide[:, ::2], radius=2.0)[0]
    for g in (a, b, c):
        assert _rows(g) == [[1], [0, 2], [1], []]


def test_delaunay_square_grid_has_no_diagonal():
    gx, gy = np.meshgrid(np.arange(3), np.arange(3))
    grid = np.stack([gx.ravel(), gy.ravel()], axis=1).astype(np.float32)
    conn, dist = mojolearn.spatial_neighbors(grid, delaunay=True)
    assert _rows(conn)[4] == [1, 3, 5, 7]
    assert len(np.asarray(conn.indices)) == 24


def test_parameters():
    conn, dist = mojolearn.spatial_neighbors(_LINE, n_neighs=1, set_diag=True)
    assert _rows(conn) == [[0, 1], [0, 1], [1, 2], [2, 3]]
    assert _rows(dist) == [[1], [0], [1], [2]]
    conn, _ = mojolearn.spatial_neighbors(_LINE, radius=(1.5, 2.0))
    assert _rows(conn) == [[], [2], [1], []]
    # api-gaps-sc: the percentile of the edges' distances 1, 1, 2, 4 (no diagonal, as Squidpy's) is 2.5
    conn, dist = mojolearn.spatial_neighbors(_LINE, n_neighs=1, percentile=75.0)
    assert _rows(conn) == [[1], [0], [1], []]
    conn, _ = mojolearn.spatial_neighbors(_LINE, n_neighs=1, set_diag=True, transform="spectral")
    w = np.asarray(conn.data)
    assert abs(float(w[0]) - 0.5) < 1e-6 and w[7] == np.float32(1.0)


def test_refusals():
    with pytest.raises(ValueError, match="repeats"):
        mojolearn.spatial_neighbors(np.array([[0, 0], [1, 0], [0, 0]], np.float32), delaunay=True)
    with pytest.raises(ValueError, match="n_neighs"):
        mojolearn.spatial_neighbors(_LINE, n_neighs=4)
    with pytest.raises(TypeError, match="n_neighs"):
        mojolearn.spatial_neighbors(_LINE, n_neighs=2.0)
    with pytest.raises(TypeError, match="delaunay"):
        mojolearn.spatial_neighbors(_LINE, delaunay=1)
    with pytest.raises(ValueError, match="radius"):
        mojolearn.spatial_neighbors(_LINE, radius=-1.0)
    with pytest.raises(ValueError, match="radius"):
        mojolearn.spatial_neighbors(_LINE, radius=(1.0, 2.0, 3.0))
    with pytest.raises(ValueError, match="percentile"):
        mojolearn.spatial_neighbors(_LINE, percentile=101.0)
    with pytest.raises(ValueError, match="transform"):
        mojolearn.spatial_neighbors(_LINE, transform="laplacian")
    with pytest.raises(ValueError, match="coord_type"):
        mojolearn.spatial_neighbors(_LINE, coord_type="visium")
    with pytest.raises(ValueError, match="n_rings"):
        mojolearn.spatial_neighbors(_LINE, n_rings=2)
    with pytest.raises(ValueError, match="n_rings"):
        mojolearn.spatial_neighbors(_LINE, coord_type="grid", n_neighs=1, n_rings=0)
    with pytest.raises(NotImplementedError, match="two columns"):
        mojolearn.spatial_neighbors(np.zeros((4, 4), np.float32))
    # lane spatial-4: three columns on one line or one plane have no tetrahedral graph
    with pytest.raises(ValueError, match="one plane"):
        mojolearn.spatial_neighbors(np.arange(12, dtype=np.float32).reshape(4, 3), delaunay=True)
    flat = np.concatenate([_square(3), np.zeros((9, 1), np.float32)], axis=1)
    with pytest.raises(ValueError, match="one plane"):
        mojolearn.spatial_neighbors(flat, delaunay=True)
    with pytest.raises(ValueError, match="repeats"):
        mojolearn.spatial_neighbors(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 0]], np.float32),
                                    delaunay=True)
    with pytest.raises(ValueError, match="NaN|infinity|finite"):
        mojolearn.spatial_neighbors(np.array([[0, 0], [np.nan, 1]], np.float32), n_neighs=1)
    # n_neighs=2 on the four points of _LINE: the default 6 is refused first (the door admits the data, then the
    # device; spatial-1, fcfaba21d7), so the call tested the n_neighs refusal, not the device (smoke2-trees-neighbors)
    with pytest.raises(ValueError, match="device"):
        mojolearn.spatial_neighbors(_LINE, n_neighs=2, device="tpu")


def _square(m):
    gx, gy = np.meshgrid(np.arange(m), np.arange(m))
    return np.stack([gx.ravel(), gy.ravel()], axis=1).astype(np.float32)


def test_grid_coordinates():
    # lane spatial-3: a 5 x 5 square array, four neighbours, one and two rings (hand-checked in the native check)
    sq = _square(5)
    conn, dist = mojolearn.spatial_neighbors(sq, coord_type="grid", n_neighs=4)
    assert _rows(conn)[12] == [7, 11, 13, 17]
    assert _rows(conn)[0] == [1, 5]
    assert set(np.asarray(dist.data).tolist()) == {1.0}
    conn, dist = mojolearn.spatial_neighbors(sq, coord_type="grid", n_neighs=4, n_rings=2)
    assert _rows(conn)[0] == [1, 2, 5, 6, 10]
    assert np.asarray(dist.data)[np.asarray(dist.indptr)[0]:np.asarray(dist.indptr)[1]].tolist() == [1, 2, 1, 2, 2]
    # a radius has no effect for the grid and a percentile is refused, as in Squidpy (gr/_build.py:98-102)
    same, _ = mojolearn.spatial_neighbors(sq, coord_type="grid", n_neighs=4, n_rings=2, radius=0.5)
    assert _rows(same) == _rows(conn)
    with pytest.raises(ValueError, match="percentile"):
        mojolearn.spatial_neighbors(sq, coord_type="grid", n_neighs=4, percentile=10.0)


def test_cosine_and_three_dimensions():
    conn, dist = mojolearn.spatial_neighbors(_LINE, n_neighs=1, transform="cosine")
    assert _rows(conn) == [[0, 2], [1], [0, 2], [3]]
    assert np.asarray(conn.data).tolist() == [1.0] * 6
    assert _rows(dist) == [[1], [0], [1], [2]]
    xyz = np.array([[0, 0, 0], [1, 0, 0], [0, 2, 0], [0, 0, 3], [5, 5, 5]], np.float32)
    conn, dist = mojolearn.spatial_neighbors(xyz, n_neighs=1)
    assert _rows(conn) == [[1], [0], [0], [0], [3]]
    conn, dist = mojolearn.spatial_neighbors(xyz, radius=2.5)
    assert _rows(conn) == [[1, 2], [0, 2], [0, 1], [], []]
    assert abs(float(np.asarray(dist.data)[1]) - 2.0) < 1e-6


def test_delaunay_three_dimensions():
    # lane spatial-4 (hand-checked in the native check): a 3 x 3 x 3 lattice gives its 54 unit edges and no face
    # or body diagonal (every cube's 8 corners are cospherical); an octahedron and its centre give the 12 sides
    # and the 6 spokes, no diagonal through the centre
    cube = np.stack(np.meshgrid(*[np.arange(3)] * 3, indexing="ij"), axis=-1).reshape(-1, 3).astype(np.float32)
    conn, dist = mojolearn.spatial_neighbors(cube, delaunay=True)
    rows = _rows(conn)
    assert len(np.asarray(conn.indices)) == 108
    assert rows[13] == [4, 10, 12, 14, 16, 22]
    assert rows[0] == [1, 3, 9]
    assert set(np.asarray(dist.data).tolist()) == {1.0}
    octa = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1], [0, 0, 0]], np.float32)
    conn, dist = mojolearn.spatial_neighbors(octa, delaunay=True)
    rows = _rows(conn)
    assert rows[6] == [0, 1, 2, 3, 4, 5]
    assert rows[0] == [2, 3, 4, 5, 6]
    a = mojolearn.spatial_neighbors(cube, delaunay=True, device="cpu")[0]
    b = mojolearn.spatial_neighbors(cube, delaunay=True)[0]
    assert np.asarray(a.indices).tolist() == np.asarray(b.indices).tolist()


def test_cpu_device_matches_default():
    a = mojolearn.spatial_neighbors(_LINE, delaunay=True)[0]
    b = mojolearn.spatial_neighbors(_LINE, delaunay=True, device="cpu")[0]
    assert np.asarray(a.indices).tolist() == np.asarray(b.indices).tolist()
    assert np.asarray(a.indptr).tolist() == np.asarray(b.indptr).tolist()
