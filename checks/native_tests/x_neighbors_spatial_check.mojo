# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""spatial_neighbors (lane spatial-1, 2026-11-29) through the door's RUN (neighbors/spatial_run.mojo
`spatial_graph_run`; x_neighbors/spatial_par.mojo `sp_drive`) on the host x_neighbors image.

    Delaunay, hand-checked: a 3 x 3 square grid (every cell cocircular) gives its 12 sides and no diagonal; three
    hull points around one inside point give all six pairs; a convex quadrilateral whose circle test picks the
    diagonal B-D gives it and not A-C; four collinear points in shuffled order give the path; a repeated point
    is refused by name
    Delaunay against an exact integer brute force on 40 points of a 1000 x 1000 integer lattice: an edge (i, j)
    exactly when some third point k makes the circle through i, j, k hold every other point strictly outside
    (general position), the graph symmetric, columns ascending, every distance the euclidean one
    kNN (k = 1), radius (inclusive), the radius interval, the percentile (numpy's linear method over the
    distances and Squidpy's diagonal zeros), set_diag and the spectral transform on points 0, 1, 3, 7 of a line,
    hand-checked

Nothing is read from a fixture pack: every point set is written here.
"""
from core.neighbors_native_driver import XnDriver
from neighbors.spatial_run import SpatialGraphRequest, SpatialGraphOutcome, spatial_graph_run
from x_neighbors.spatial_par import SP_SOURCE_DELAUNAY, SP_SOURCE_KNN, SP_SOURCE_RADIUS, SP_TRANSFORM_NONE, SP_TRANSFORM_SPECTRAL
from x_neighbors.native_descriptor_host import xn_native_v1
from std.math import sqrt
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require


def graph(xy: List[Float32], source: Int, k: Int = 0, radius: Float64 = 0.0, interval: Bool = False,
          lo: Float64 = 0.0, hi: Float64 = 0.0, percentile: Float64 = -1.0, set_diag: Bool = False,
          transform: Int = SP_TRANSFORM_NONE) raises -> SpatialGraphOutcome:
    var n = len(xy) // 2
    return spatial_graph_run(XnDriver(xn_native_v1), SpatialGraphRequest(
        Int(xy.unsafe_ptr()), n, source, k, radius, interval, lo, hi, percentile, set_diag, transform))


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
    # a repeated point
    var dup: List[Float32] = [0, 0, 1, 0, 0, 0]
    var refused = False
    try:
        _ = graph(dup, SP_SOURCE_DELAUNAY)
    except error:
        refused = String(error).find("repeats") >= 0
    require(refused, "a repeated point is refused by name")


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
    var n = 40
    var px = List[Int]()
    var py = List[Int]()
    var state = UInt64(20261129)
    for _ in range(n):  # small-loop: the 40 lattice points (a fixed linear congruential stream)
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
            var ref = sqrt(dx * dx + dy * dy)
            require(abs(d - ref) <= ref * 1.0e-6, "brute force: distance (" + String(i) + ", " + String(j) + ")")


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
    # Squidpy's Dst.data of the kNN graph: 1, 1, 2, 4 and four diagonal zeros; numpy's 75th percentile of the
    # eight is 1 + (2 - 1) * 0.25 = 1.25, so the distances 2 and 4 go
    var pc = graph(xy, SP_SOURCE_KNN, k=1, percentile=75.0)
    require(pc.conn_nnz == 2 and pc.dist_nnz == 2, "percentile 75: the edges 0 - 1 kept, 2 and 4 pruned")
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


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
