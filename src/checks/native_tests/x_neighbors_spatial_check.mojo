# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""spatial_neighbors (lane spatial-1, 2026-11-29) through the door's RUN (neighbors/spatial_run.mojo
`spatial_graph_run`; x_neighbors/spatial_par.mojo `sp_drive`) on the host x_neighbors image.

    Delaunay, hand-checked: a 3 x 3 square grid (every cell cocircular) gives its 12 sides and no diagonal; three
    hull points around one inside point give all six pairs; a convex quadrilateral whose circle test picks the
    diagonal B-D gives it and not A-C; four collinear points in shuffled order give the path; a repeated point
    has no edge
    Delaunay against an exact integer brute force on 40 points of a 1000 x 1000 integer lattice: an edge (i, j)
    exactly when some third point k makes the circle through i, j, k hold every other point strictly outside
    (general position), the graph symmetric, columns ascending, every distance the euclidean one
    kNN (k = 1), radius (inclusive), the radius interval, the percentile (numpy's linear method over the
    distances and Squidpy's diagonal zeros), set_diag and the spectral transform on points 0, 1, 3, 7 of a line,
    hand-checked
    lane spatial-3 (2026-11-29): the grid kNN against an integer brute force (ties by index) in 2-D and 3-D, the
    3-D radius graph against it; coord_type='grid' on a 5 x 5 square array (n_neighs 4: neigh_correct drops a
    corner's diagonal and its two-step neighbour; one and two rings, the ring numbers as distances) and with
    the Delaunay base on a 3 x 3 array; the cosine transform on the line, hand-checked with and without the
    diagonal
    lane spatial-4 (2026-11-29): the exact 3-D predicates on hand-checked spheres (sides, diameter, collinear
    order, a row at 2^59); the 3-D Delaunay graph hand-checked (a 3 x 3 x 3 lattice and one cube: the cube edges
    only; an octahedron and its centre; a tetrahedron and an inside point; the interval pruning with set_diag)
    and against a brute force over tetrahedra on 24 points of a 1000^3 box, also shifted and scaled; the
    refusals of collinear and coplanar points; a repeated point has no edge

Nothing is read from a fixture pack: every point set is written here.
"""
from neighbors.neighbors_native_driver import XnDriver
from neighbors.spatial_run import SpatialGraphRequest, SpatialGraphOutcome, spatial_graph_run
from x_neighbors.spatial_par import SP_SOURCE_DELAUNAY, SP_SOURCE_KNN, SP_SOURCE_RADIUS, SP_TRANSFORM_NONE, SP_TRANSFORM_SPECTRAL
from x_neighbors.spatial_par import SP_TRANSFORM_COSINE
from x_neighbors.native_descriptor_host import xn_native_v1
from x_neighbors.spatial_exact import h_point, h_origin, h_plane, h_side, h_diameter, h_farther
from std.math import sqrt
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require


def graph(xy: List[Float32], source: Int, k: Int = 0, radius: Float64 = 0.0, interval: Bool = False,
          lo: Float64 = 0.0, hi: Float64 = 0.0, percentile: Float64 = -1.0, set_diag: Bool = False,
          transform: Int = SP_TRANSFORM_NONE, dim: Int = 2, grid: Bool = False,
          n_rings: Int = 1) raises -> SpatialGraphOutcome:
    var n = len(xy) // dim
    return spatial_graph_run(XnDriver(xn_native_v1), SpatialGraphRequest(
        Int(xy.unsafe_ptr()), n, source, k, radius, interval, lo, hi, percentile, set_diag, transform, dim, grid,
        n_rings, 0, 0, 0))


def row_of(g: SpatialGraphOutcome, i: Int, dist: Bool) -> List[Int]:
    var out = List[Int]()
    if dist:
        for e in range(Int(g.dist_indptr[i]), Int(g.dist_indptr[i + 1])):  # small-loop: one row
            out.append(Int(g.dist_indices[e]))
    else:
        for e in range(Int(g.conn_indptr[i]), Int(g.conn_indptr[i + 1])):  # small-loop: one row
            out.append(Int(g.conn_indices[e]))
    return out^


def same(a: List[Int], b: List[Int]) -> Bool:
    if len(a) != len(b):
        return False
    for i in range(len(a)):  # small-loop: a short row
        if a[i] != b[i]:
            return False
    return True


def show(a: List[Int]) -> String:
    var s = String("[")
    for i in range(len(a)):  # small-loop: a short row
        s += String(a[i]) + (", " if i + 1 < len(a) else "")
    return s + "]"


def expect_row(g: SpatialGraphOutcome, i: Int, want: List[Int], what: String) raises:
    var got = row_of(g, i, False)
    require(same(got, want), what + ": row " + String(i) + " = " + show(got) + ", expected " + show(want))


def test_delaunay_hand_checked() raises:
    # 3 x 3 unit grid, point (x, y) = index 3 y + x: the four-neighbour grid, no diagonal
    var grid = List[Float32]()
    for y in range(3):  # small-loop: the grid rows
        for x in range(3):
            grid.append(Float32(x))
            grid.append(Float32(y))
    var g = graph(grid, SP_SOURCE_DELAUNAY)
    require(g.conn_nnz == 24, "grid: " + String(g.conn_nnz) + " entries, expected the 24 of 12 sides")
    expect_row(g, 4, [1, 3, 5, 7], "grid")
    expect_row(g, 0, [1, 3], "grid")
    expect_row(g, 8, [5, 7], "grid")
    require(g.dist_nnz == 24 and g.dist_data[0] == Float32(1), "grid: the distances are the unit sides")
    # three hull points around an inside point: every pair
    var tri: List[Float32] = [0, 0, 4, 0, 0, 4, 1, 1]
    var t = graph(tri, SP_SOURCE_DELAUNAY)
    require(t.conn_nnz == 12, "triangle + inside point: " + String(t.conn_nnz) + " entries, expected 12")
    # A(0,0) B(2,0) C(3,2) D(0,1): C lies outside the circle through A, B, D, so the diagonal is B-D
    var quad: List[Float32] = [0, 0, 2, 0, 3, 2, 0, 1]
    var q = graph(quad, SP_SOURCE_DELAUNAY)
    expect_row(q, 0, [1, 3], "quad")
    expect_row(q, 1, [0, 2, 3], "quad")
    expect_row(q, 2, [1, 3], "quad")
    expect_row(q, 3, [0, 1, 2], "quad")
    # collinear, shuffled: x = 2, 0, 3, 1 -> the path 1 - 3 - 0 - 2
    var line: List[Float32] = [2, 0, 0, 0, 3, 0, 1, 0]
    var l = graph(line, SP_SOURCE_DELAUNAY)
    expect_row(l, 0, [2, 3], "line")
    expect_row(l, 1, [3], "line")
    expect_row(l, 2, [0], "line")
    expect_row(l, 3, [0, 1], "line")
    # a repeated point: the lower one is in the graph, the other has no edge
    var dup: List[Float32] = [0, 0, 1, 0, 0, 0]
    var twin = graph(dup, SP_SOURCE_DELAUNAY)
    expect_row(twin, 0, [1], "a repeated point")
    expect_row(twin, 1, [0], "a repeated point")
    require(twin.conn_nnz == 2, "a repeated point has no edge")


def _lift(x: Int, y: Int) -> Int:
    return x * x + y * y


def _inside(ax: Int, ay: Int, bx: Int, by: Int, cx: Int, cy: Int, dx: Int, dy: Int) -> Int:
    """The exact in-circle determinant of d against the circle through a, b, c (positive inside when a, b, c
    are counterclockwise). Lattice coordinates below 1000: every term fits 64 bits."""
    var adx = ax - dx
    var ady = ay - dy
    var bdx = bx - dx
    var bdy = by - dy
    var cdx = cx - dx
    var cdy = cy - dy
    return (_lift(adx, ady) * (bdx * cdy - cdx * bdy) - _lift(bdx, bdy) * (adx * cdy - cdx * ady)
            + _lift(cdx, cdy) * (adx * bdy - bdx * ady))


def test_delaunay_against_brute_force() raises:
    # lane fixtures-light-2, 2026-11-29: 24 points (was 40): the brute force is quartic in n (its worst case 2.56M
    # in-circle tests at 40, 330k at 24); every point is the per-point wrap's own item at any n, and the oracle is
    # this brute force, so no stored number depends on n
    var n = 24
    var px = List[Int]()
    var py = List[Int]()
    var state = UInt64(20261129)
    for _ in range(n):  # small-loop: the 24 lattice points (a fixed linear congruential stream)
        state = state * UInt64(6364136223846793005) + UInt64(1442695040888963407)
        px.append(Int((state >> UInt64(33)) % UInt64(1000)))
        state = state * UInt64(6364136223846793005) + UInt64(1442695040888963407)
        py.append(Int((state >> UInt64(33)) % UInt64(1000)))
    var xy = List[Float32]()
    for i in range(n):  # small-loop: the coordinates
        xy.append(Float32(px[i]))
        xy.append(Float32(py[i]))
    var g = graph(xy, SP_SOURCE_DELAUNAY)
    for i in range(n):  # small-loop: every pair of the brute force
        var want = List[Int]()
        for j in range(n):
            if j == i:
                continue
            var edge = False
            for k in range(n):
                if k == i or k == j:
                    continue
                var o = (px[j] - px[i]) * (py[k] - py[i]) - (py[j] - py[i]) * (px[k] - px[i])
                if o == 0:
                    continue
                var empty = True
                for m in range(n):
                    if m == i or m == j or m == k:
                        continue
                    var v = _inside(px[i], py[i], px[j], py[j], px[k], py[k], px[m], py[m])
                    if (v if o > 0 else -v) >= 0:
                        empty = False
                        break
                if empty:
                    edge = True
                    break
            if edge:
                want.append(j)
        expect_row(g, i, want, "brute force")
        for e in range(Int(g.dist_indptr[i]), Int(g.dist_indptr[i + 1])):  # small-loop: the row's distances
            var j = Int(g.dist_indices[e])
            var dx = Float64(px[j] - px[i])
            var dy = Float64(py[j] - py[i])
            var d = Float64(g.dist_data[e])
            var exact = sqrt(dx * dx + dy * dy)
            require(abs(d - exact) <= exact * 1.0e-6, "brute force: distance (" + String(i) + ", " + String(j) + ")")


def test_knn_radius_and_pruning() raises:
    # points 0, 1, 3, 7 on the x axis
    var xy: List[Float32] = [0, 0, 1, 0, 3, 0, 7, 0]
    var k1 = graph(xy, SP_SOURCE_KNN, k=1)
    expect_row(k1, 0, [1], "knn")
    expect_row(k1, 1, [0], "knn")
    expect_row(k1, 2, [1], "knn")
    expect_row(k1, 3, [2], "knn")
    require(k1.dist_data[2] == Float32(2) and k1.dist_data[3] == Float32(4), "knn: distances 2 and 4")
    var r = graph(xy, SP_SOURCE_RADIUS, radius=2.0)
    expect_row(r, 0, [1], "radius 2 (inclusive)")
    expect_row(r, 1, [0, 2], "radius 2 (inclusive)")
    expect_row(r, 2, [1], "radius 2 (inclusive)")
    expect_row(r, 3, List[Int](), "radius 2 (inclusive)")
    var iv = graph(xy, SP_SOURCE_RADIUS, radius=2.0, interval=True, lo=1.5, hi=2.0)
    require(iv.conn_nnz == 2, "interval [1.5, 2]: the two entries of the edge 1 - 3")
    expect_row(iv, 1, [2], "interval")
    # Squidpy's off-diagonal Dst.data of the kNN graph (squidpy gr/neighbors.py:459-463; api-gaps-sc: the
    # diagonal zeros are not counted): 1, 1, 2, 4; numpy's 75th percentile is 2 + (4 - 2) * 0.25 = 2.5, so only
    # the distance 4 goes
    var pc = graph(xy, SP_SOURCE_KNN, k=1, percentile=75.0)
    require(pc.conn_nnz == 3 and pc.dist_nnz == 3, "percentile 75: the edges of 1 and 2 kept, 4 pruned")
    # with set_diag the four diagonal entries are stored and still not counted: the same threshold
    var pd = graph(xy, SP_SOURCE_KNN, k=1, percentile=75.0, set_diag=True)
    require(pd.conn_nnz == 7 and pd.dist_nnz == 3, "percentile 75 + set_diag: 3 edges and the 4 diagonal ones")
    # set_diag + spectral: column sums 2, 3, 2, 1
    var sp = graph(xy, SP_SOURCE_KNN, k=1, set_diag=True, transform=SP_TRANSFORM_SPECTRAL)
    expect_row(sp, 0, [0, 1], "spectral")
    expect_row(sp, 3, [2, 3], "spectral")
    var c: List[Float64] = [2.0, 3.0, 2.0, 1.0]
    var rows: List[Int] = [0, 0, 1, 1, 2, 2, 3, 3]
    var cols: List[Int] = [0, 1, 0, 1, 1, 2, 2, 3]
    require(sp.conn_nnz == 8, "spectral: eight entries with the diagonal")
    for e in range(8):  # small-loop: the eight weights
        var want = 1.0 / sqrt(c[rows[e]] * c[cols[e]])
        var w = Float64(sp.conn_data[e])
        require(abs(w - want) <= want * 1.0e-6, "spectral: weight " + String(e) + " = " + String(w))
    require(sp.dist_nnz == 4, "spectral: the distances keep no diagonal")


# ------------------------------------------------------------------ lane spatial-3
def lattice_points(n: Int, dim: Int, side: Int, seed: Int) -> List[Int]:
    """n points of dim small integer coordinates in [0, side) from a fixed LCG (repeats and ties on purpose)."""
    var out = List[Int]()
    var s = seed
    for _ in range(n * dim):  # small-loop: the fixture's coordinates
        s = (s * 1103515245 + 12345) % 2147483648
        out.append((s // 65536) % side)
    return out^


def as_f32(v: List[Int]) -> List[Float32]:
    var out = List[Float32]()
    for i in range(len(v)):  # small-loop: the fixture's coordinates
        out.append(Float32(v[i]))
    return out^


def sq_int(p: List[Int], dim: Int, i: Int, j: Int) -> Int:
    var s = 0
    for a in range(dim):  # small-loop: the coordinates
        var d = p[i * dim + a] - p[j * dim + a]
        s += d * d
    return s


def brute_knn(p: List[Int], dim: Int, n: Int, i: Int, k: Int) -> List[Int]:
    """Point i's k nearest others by (squared distance, index), returned ascending by index."""
    var taken = List[Bool](length=n, fill=False)
    taken[i] = True
    var got = List[Int]()
    for _ in range(k):  # small-loop: k selections
        var best = -1
        for j in range(n):  # small-loop: the fixture's points
            if taken[j]:
                continue
            if best < 0 or sq_int(p, dim, i, j) < sq_int(p, dim, i, best):
                best = j
        taken[best] = True
        got.append(best)
    var out = List[Int]()
    for j in range(n):  # small-loop: ascending by index
        if taken[j] and j != i:
            out.append(j)
    return out^


def test_grid_knn_against_brute_force() raises:
    # 80 points of a 12 x 12 integer lattice in 2-D and 60 of a 6^3 one in 3-D: many equal distances, some
    # repeated points; the grid search must give the brute force's (distance, index) choice exactly
    for which in range(2):  # small-loop: 2-D, 3-D
        var dim = 2 + which
        var n = 80 if dim == 2 else 60
        var p = lattice_points(n, dim, 12 if dim == 2 else 6, 7 + which)
        var g = graph(as_f32(p), SP_SOURCE_KNN, k=5, dim=dim)
        for i in range(n):  # small-loop: every row
            expect_row(g, i, brute_knn(p, dim, n, i, 5), "grid kNN (" + String(dim) + "-D)")
        for e in range(Int(g.dist_indptr[n])):  # small-loop: the distances
            require(g.dist_data[e] > Float32(0), "kNN distances: a repeated point's zero distance is dropped")
    # 3-D radius 2 (inclusive: squared distance <= 4), every other point, repeats included
    var p3 = lattice_points(60, 3, 6, 11)
    var r3 = graph(as_f32(p3), SP_SOURCE_RADIUS, radius=2.0, dim=3)
    for i in range(60):  # small-loop: every row
        var want = List[Int]()
        for j in range(60):  # small-loop: the fixture's points
            if j != i and sq_int(p3, 3, i, j) <= 4:
                want.append(j)
        expect_row(r3, i, want, "3-D radius")


def test_grid_coordinates_hand_checked() raises:
    # a 5 x 5 unit square array, point (x, y) = 5 y + x; n_neighs 4: the median kNN distance is 1 (80 of the
    # 100), so neigh_correct keeps the distance-1 edges: the four-neighbour lattice
    var sq = List[Float32]()
    for y in range(5):  # small-loop: rows
        for x in range(5):  # small-loop: columns
            sq.append(Float32(x))
            sq.append(Float32(y))
    var one = graph(sq, SP_SOURCE_KNN, k=4, grid=True, n_rings=1)
    expect_row(one, 12, [7, 11, 13, 17], "grid, one ring")
    expect_row(one, 0, [1, 5], "grid, one ring: the corner's diagonal and its two-step neighbour are dropped")
    for e in range(one.dist_nnz):  # small-loop: the distances
        require(one.dist_data[e] == Float32(1) and one.conn_data[e] == Float32(1), "grid, one ring: weights 1")
    var two = graph(sq, SP_SOURCE_KNN, k=4, grid=True, n_rings=2)
    expect_row(two, 12, [2, 6, 7, 8, 10, 11, 13, 14, 16, 17, 18, 22], "grid, two rings")
    expect_row(two, 0, [1, 2, 5, 6, 10], "grid, two rings: the corner")
    var hop: List[Float32] = [1, 2, 1, 2, 2]
    for e in range(5):  # small-loop: row 0's ring numbers
        require(two.dist_data[Int(two.dist_indptr[0]) + e] == hop[e], "grid, two rings: the corner's ring numbers")
    var diag = graph(sq, SP_SOURCE_KNN, k=4, grid=True, n_rings=2, set_diag=True)
    expect_row(diag, 0, [0, 1, 2, 5, 6, 10], "grid, two rings, set_diag")
    require(len(row_of(diag, 0, True)) == 5, "grid: the distances keep no diagonal")
    # the Delaunay base on a 3 x 3 array (its four-neighbour subdivision), two rings
    var s3 = List[Float32]()
    for y in range(3):  # small-loop: rows
        for x in range(3):  # small-loop: columns
            s3.append(Float32(x))
            s3.append(Float32(y))
    var dt = graph(s3, SP_SOURCE_DELAUNAY, grid=True, n_rings=2)
    expect_row(dt, 4, [0, 1, 2, 3, 5, 6, 7, 8], "grid on the Delaunay base, two rings")
    expect_row(dt, 0, [1, 2, 3, 4, 6], "grid on the Delaunay base, two rings: the corner")


def test_cosine_hand_checked() raises:
    # the line 0, 1, 3, 7 with k = 1: rows {1}, {0}, {1}, {2}; rows 0 and 2 share column 1
    var xy: List[Float32] = [0, 0, 1, 0, 3, 0, 7, 0]
    var c = graph(xy, SP_SOURCE_KNN, k=1, transform=SP_TRANSFORM_COSINE)
    expect_row(c, 0, [0, 2], "cosine")
    expect_row(c, 1, [1], "cosine")
    expect_row(c, 2, [0, 2], "cosine")
    expect_row(c, 3, [3], "cosine")
    for e in range(c.conn_nnz):  # small-loop: six weights
        require(c.conn_data[e] == Float32(1), "cosine: every shared column of one-entry rows weighs 1")
    require(c.dist_nnz == 4 and Int(c.dist_indices[0]) == 1, "cosine: the distances are not transformed")
    # with the diagonal: rows {0, 1}, {0, 1}, {1, 2}, {2, 3}; (0, 1) share 2 of 2 and 2: 1; (0, 2), (1, 2),
    # (2, 3) share one: 1 / 2
    var d = graph(xy, SP_SOURCE_KNN, k=1, set_diag=True, transform=SP_TRANSFORM_COSINE)
    expect_row(d, 0, [0, 1, 2], "cosine, set_diag")
    expect_row(d, 3, [2, 3], "cosine, set_diag")
    var w0: List[Float32] = [1, 1, 0.5]
    for e in range(3):  # small-loop: row 0's weights
        require(d.conn_data[Int(d.conn_indptr[0]) + e] == w0[e], "cosine, set_diag: row 0's weights")
    require(d.conn_data[Int(d.conn_indptr[3])] == Float32(0.5), "cosine, set_diag: (3, 2)")


# ------------------------------------------------------------------ lane spatial-4: the 3-D Delaunay graph
def test_exact_3d_predicates() raises:
    # the inverted rows of the offsets (1, 0, 0), (0, 1, 0), (0, 0, 1) about the centre point p: their plane is the
    # sphere through p of centre (1/2, 1/2, 1/2) and diameter sqrt 3; (1, 1, 1) and (1, 1, 0) lie on it,
    # (2, 2, 2) and (1, 1, -1) outside it (the origin's side of the plane)
    var a = h_point(Int64(1), Int64(0), Int64(0))
    var b = h_point(Int64(0), Int64(1), Int64(0))
    var c = h_point(Int64(0), Int64(0), Int64(1))
    var k = h_plane(a, b, c)
    var o = h_side(k, h_origin())
    require(o != 0, "the origin is off the plane of three inverted points not cospherical with it in a plane")
    require(h_side(k, h_point(Int64(1), Int64(1), Int64(1))) == 0, "(1, 1, 1) lies on the sphere of the cube")
    require(h_side(k, h_point(Int64(1), Int64(1), Int64(0))) == 0, "(1, 1, 0) lies on the sphere of the cube")
    require(h_side(k, h_point(Int64(2), Int64(2), Int64(2))) == o, "(2, 2, 2) is outside: the origin's side")
    require(h_side(k, h_point(Int64(1), Int64(1), Int64(-1))) == o, "(1, 1, -1) is outside")
    var d = Float64(h_diameter(k, 0))
    require(abs(d - sqrt(3.0)) <= 1.0e-5, "the sphere's diameter is sqrt 3, got " + String(d))
    var big = h_point(Int64(1) << Int64(59), Int64(1) << Int64(58), -(Int64(1) << Int64(59)))
    require(h_side(h_plane(a, b, big), big) == 0, "a row of its own plane lies on it, at 2^59")
    # the plane through the origin: (1, 0, 0), (0, 1, 0) and the origin itself has kw = 0
    require(h_diameter(h_plane(a, b, h_origin()), 0) > Float32(3.0e38), "a plane through the origin: no bound")
    # collinear order on the inverted line through (1, 0, 0) and (0, 1, 0): (1/2, 1/2, 0) is the point (1, 1, 0)
    var mid = h_point(Int64(1), Int64(1), Int64(0))
    require(h_farther(a, mid, b) and not h_farther(a, b, mid), "the order along an inverted segment")


def delaunay3_rows(p: List[Int], n: Int) -> List[List[Int]]:
    """The brute-force 3-D Delaunay graph of n points in general position (integer coordinates): the edges of
    every tetrahedron whose circumsphere holds every other point strictly outside, read through the inversion
    about its first vertex (the sphere is the plane of the other three inverted vertices, its inside the side
    away from the origin)."""
    var adj = List[List[Bool]]()
    for _ in range(n):  # small-loop: the adjacency rows
        adj.append(List[Bool](length=n, fill=False))
    for i in range(n):  # small-loop: the brute force over tetrahedra
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                for l in range(k + 1, n):
                    var rj = h_point(Int64(p[3 * j] - p[3 * i]), Int64(p[3 * j + 1] - p[3 * i + 1]),
                                     Int64(p[3 * j + 2] - p[3 * i + 2]))
                    var rk = h_point(Int64(p[3 * k] - p[3 * i]), Int64(p[3 * k + 1] - p[3 * i + 1]),
                                     Int64(p[3 * k + 2] - p[3 * i + 2]))
                    var rl = h_point(Int64(p[3 * l] - p[3 * i]), Int64(p[3 * l + 1] - p[3 * i + 1]),
                                     Int64(p[3 * l + 2] - p[3 * i + 2]))
                    var pl = h_plane(rj, rk, rl)
                    var so = h_side(pl, h_origin())
                    if so == 0:
                        continue  # a flat tetrahedron
                    var empty = True
                    for m in range(n):  # small-loop: every other point
                        if m == i or m == j or m == k or m == l:
                            continue
                        var rm = h_point(Int64(p[3 * m] - p[3 * i]), Int64(p[3 * m + 1] - p[3 * i + 1]),
                                         Int64(p[3 * m + 2] - p[3 * i + 2]))
                        if h_side(pl, rm) != so:
                            empty = False
                            break
                    if empty:
                        var v: List[Int] = [i, j, k, l]
                        for x in range(4):  # small-loop: the six edges
                            for y in range(4):
                                if x != y:
                                    adj[v[x]][v[y]] = True
    var out = List[List[Int]]()
    for i in range(n):  # small-loop: ascending rows
        var row = List[Int]()
        for j in range(n):
            if adj[i][j]:
                row.append(j)
        out.append(row^)
    return out^


def test_delaunay3_hand_checked() raises:
    # the 3 x 3 x 3 lattice, point (x, y, z) = 9 x + 3 y + z: every cube's 8 corners are cospherical, so the
    # graph is the 54 unit edges, no face or body diagonal
    var cube = List[Float32]()
    for x in range(3):  # small-loop: the lattice
        for y in range(3):
            for z in range(3):
                cube.append(Float32(x))
                cube.append(Float32(y))
                cube.append(Float32(z))
    var g = graph(cube, SP_SOURCE_DELAUNAY, dim=3)
    require(g.conn_nnz == 108, "3-D lattice: " + String(g.conn_nnz) + " entries, expected the 108 of 54 edges")
    expect_row(g, 13, [4, 10, 12, 14, 16, 22], "3-D lattice")
    expect_row(g, 0, [1, 3, 9], "3-D lattice")
    expect_row(g, 26, [17, 23, 25], "3-D lattice")
    for e in range(g.dist_nnz):  # small-loop: the distances
        require(g.dist_data[e] == Float32(1), "3-D lattice: every edge has length 1")
    # one cube alone: its 12 edges
    var one = List[Float32]()
    for x in range(2):  # small-loop: the corners
        for y in range(2):
            for z in range(2):
                one.append(Float32(x))
                one.append(Float32(y))
                one.append(Float32(z))
    var u = graph(one, SP_SOURCE_DELAUNAY, dim=3)
    require(u.conn_nnz == 24, "unit cube: " + String(u.conn_nnz) + " entries, expected the 24 of 12 edges")
    expect_row(u, 0, [1, 2, 4], "unit cube")
    expect_row(u, 7, [3, 5, 6], "unit cube")
    # an octahedron and its centre: 12 sides and 6 spokes, no diagonal through the centre
    var octa: List[Float32] = [1, 0, 0, -1, 0, 0, 0, 1, 0, 0, -1, 0, 0, 0, 1, 0, 0, -1, 0, 0, 0]
    var oc = graph(octa, SP_SOURCE_DELAUNAY, dim=3)
    require(oc.conn_nnz == 36, "octahedron + centre: " + String(oc.conn_nnz) + " entries, expected 36")
    expect_row(oc, 6, [0, 1, 2, 3, 4, 5], "octahedron + centre")
    expect_row(oc, 0, [2, 3, 4, 5, 6], "octahedron + centre")
    # a tetrahedron and a point inside it: every pair
    var tet: List[Float32] = [0, 0, 0, 4, 0, 0, 0, 4, 0, 0, 0, 4, 1, 1, 1]
    var t = graph(tet, SP_SOURCE_DELAUNAY, dim=3)
    require(t.conn_nnz == 20, "tetrahedron + inside point: " + String(t.conn_nnz) + " entries, expected 20")
    # radius pruning and set_diag on the lattice: the interval [0.5, 0.9] removes every edge
    var iv = graph(cube, SP_SOURCE_DELAUNAY, interval=True, lo=0.5, hi=0.9, set_diag=True, dim=3)
    require(iv.conn_nnz == 27 and iv.dist_nnz == 0, "3-D Delaunay, interval [0.5, 0.9] with set_diag: the diagonal")
    # a tetrahedron whose second corner is given twice: its six edges, none of the later copy
    var dup: List[Float32] = [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0]
    var twin = graph(dup, SP_SOURCE_DELAUNAY, dim=3)
    require(twin.conn_nnz == 12, "3-D repeated point: " + String(twin.conn_nnz) + " entries, expected 12")
    expect_row(twin, 1, [0, 2, 3], "3-D repeated point")
    # refusals: four collinear points, a flat 3 x 3 grid
    var line: List[Float32] = [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3]
    var flat = List[Float32]()
    for x in range(3):  # small-loop: a flat grid
        for y in range(3):
            flat.append(Float32(x))
            flat.append(Float32(y))
            flat.append(Float32(2))
    var cases = [line.copy(), flat.copy()]
    for w in range(2):  # small-loop: two refusals
        var refused = False
        try:
            _ = graph(cases[w], SP_SOURCE_DELAUNAY, dim=3)
        except error:
            refused = String(error).find("one plane") >= 0
        require(refused, "3-D Delaunay refusal " + String(w) + " names 'one plane'")


def test_delaunay3_against_brute_force() raises:
    # 24 points of a 1000^3 integer box (general position for this stream): the graph is the brute force's, it is
    # symmetric, and every distance is the euclidean one
    var n = 24
    var p = List[Int]()
    var state = UInt64(20261130)
    for _ in range(3 * n):  # small-loop: the coordinates (a fixed linear congruential stream)
        state = state * UInt64(6364136223846793005) + UInt64(1442695040888963407)
        p.append(Int((state >> UInt64(33)) % UInt64(1000)))
    var g = graph(as_f32(p), SP_SOURCE_DELAUNAY, dim=3)
    var want = delaunay3_rows(p, n)
    for i in range(n):  # small-loop: every row
        expect_row(g, i, want[i], "3-D brute force")
        for e in range(Int(g.dist_indptr[i]), Int(g.dist_indptr[i + 1])):  # small-loop: the row's distances
            var j = Int(g.dist_indices[e])
            var s = Float64(sq_int(p, 3, i, j))
            require(abs(Float64(g.dist_data[e]) - sqrt(s)) <= sqrt(s) * 1.0e-6, "3-D distance (" + String(i)
                    + ", " + String(j) + ")")
    # shifted by 2^14 and scaled by 2^-4 (exact in float32: 19 bits): the same integers up to the exact shift, so
    # the same graph (the predicates are exact on the coordinates as given)
    var q = List[Float32]()
    for w in range(3 * n):  # small-loop: the coordinates
        q.append(Float32(16384.0 + Float64(p[w]) * 0.0625))
    var h = graph(q, SP_SOURCE_DELAUNAY, dim=3)
    for i in range(n):  # small-loop: every row
        expect_row(h, i, want[i], "3-D brute force, shifted and scaled")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
