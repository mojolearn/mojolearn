# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHERE THE LINES OF A PICTURE GO: the segments scipy.spatial's three plot_2d functions draw. (The grid of a decision boundary, whose
points go to an estimator, is plots/grid.mojo's and runs on the device.)

A VORONOI RIDGE between the points p and q with both its vertices is the segment between them. One that ends at infinity goes from its
one vertex v along the ridge's normal n = (-t_y, t_x), t = (q - p) / |q - p|, away from the points' mean c: the sign of
((p + q) / 2 - c) . n (turned about for the farthest-point diagram), as far as the longer side of the points' box times the ratio of
its sides: SciPy's formula, the far end being outside the picture.

THE MARGIN of a picture is a tenth of the box's sides (SciPy's).

WHY ON THE HOST, each (its call says so in a notice on a GPU library: plots/plots_entry.mojo). An edge of two triangles is drawn once:
the edges are put in order and counted before the answer has a size. A hull has a few sides, and their ends are read for a plotting
library, which draws on the host. A diagram's ridges are sorted into those that end and those that do not: how many of each there
are, and so the answers' sizes, follows from the values.

The arithmetic is binary64 in a stated order (core/d64_words.mojo), so every machine has the same coordinates: a task a part of the
ridges or of the rows over the cores. No state."""
from core.d64_words import D64, D64_HALF, D64_ONE, D64_ZERO, dabs, dadd, ddiv, deq, dgt, dlt, dmul, dneg, dsqrt, dsub, dv, dw
from core.host_column import host_items

comptime _BLOCK = 4096


struct Box(Movable):
    """The points' least and greatest coordinates and their mean, x then y."""
    var low: List[D64]
    var high: List[D64]
    var mean: List[D64]

    def __init__(out self, points: Span[Float64, _], n: Int, what: String) raises:
        """`points`: n rows of two. The sums are made in blocks of 4096 rows, added in order."""
        if n < 1:
            raise Error("ValueError: mojolearn: " + what + " has no points")
        var blocks = (n + _BLOCK - 1) // _BLOCK
        var held = List[D64](length=6 * blocks, fill=D64_ZERO)

        def one(b: Int) {mut held, imm points, imm n}:
            for axis in range(2):  # small-loop(x and y)
                var low = dw(points[2 * b * _BLOCK + axis])
                var high = low
                var sum = D64_ZERO
                for i in range(b * _BLOCK, min((b + 1) * _BLOCK, n)):  # this block's points
                    var x = dw(points[2 * i + axis])
                    low = x if dlt(x, low) else low
                    high = x if dgt(x, high) else high
                    sum = dadd(sum, x)
                held[6 * b + axis] = low
                held[6 * b + 2 + axis] = high
                held[6 * b + 4 + axis] = sum

        host_items(one, blocks, 8 * n)
        self.low = [held[0], held[1]]
        self.high = [held[2], held[3]]
        self.mean = [held[4], held[5]]
        for b in range(1, blocks):  # small-loop(a block of 4096 points each)
            for axis in range(2):  # small-loop(x and y)
                self.low[axis] = held[6 * b + axis] if dlt(held[6 * b + axis], self.low[axis]) else self.low[axis]
                self.high[axis] = held[6 * b + 2 + axis] if dgt(held[6 * b + 2 + axis], self.high[axis]) else self.high[axis]
                self.mean[axis] = dadd(self.mean[axis], held[6 * b + 4 + axis])
        for axis in range(2):  # small-loop(x and y)
            self.mean[axis] = ddiv(self.mean[axis], dw(Float64(n)))

    def bounds(self) -> List[Float64]:
        """The picture's limits: a row (least, greatest) an axis."""
        var tenth = dw(0.1)
        var got = List[Float64]()
        for axis in range(2):  # small-loop(x and y)
            var margin = dmul(tenth, dsub(self.high[axis], self.low[axis]))
            got.append(dv(dsub(self.low[axis], margin)))
            got.append(dv(dadd(self.high[axis], margin)))
        return got^


def line_ends(points: Span[Float64, _], n: Int, ends: Span[Int32, _], lines: Int, what: String) raises -> List[Float64]:
    """The two ends' coordinates of each of `lines` lines between points: (lines, 2, 2)."""
    for k in range(2 * lines):  # small-loop(once a picture: the ends are points)
        if ends[k] < 0 or Int(ends[k]) >= n:
            raise Error("ValueError: mojolearn: " + what + " names the point " + String(Int(ends[k])) + " of " + String(n))
    var got = List[Float64](length=4 * lines, fill=0.0)

    def one(k: Int) {mut got, imm points, imm ends}:
        got[2 * k] = points[2 * Int(ends[k])]
        got[2 * k + 1] = points[2 * Int(ends[k]) + 1]

    host_items(one, 2 * lines, 4 * lines)
    return got^


def triangle_edges(simplices: Span[Int32, _], m: Int, n: Int) raises -> List[Int32]:
    """The edges of m triangles over n points, each once: the lesser point first, by it and then by the other."""
    var starts = List[Int](length=n + 1, fill=0)
    for k in range(3 * m):  # small-loop(once a picture: how many edges begin at each point)
        var a = simplices[k]
        var b = simplices[k - 2 if k % 3 == 2 else k + 1]
        if a < 0 or b < 0 or Int(a) >= n or Int(b) >= n:
            raise Error("ValueError: mojolearn.spatial.delaunay_plot_2d: a simplex names a point that is not one of the " + String(n))
        starts[Int(min(a, b)) + 1] += 1
    for i in range(n):  # small-loop(the running sum)
        starts[i + 1] += starts[i]
    var others = List[Int32](length=3 * m, fill=Int32(0))
    var filled = starts.copy()
    for k in range(3 * m):  # small-loop(the same edges, laid by their lesser point)
        var a = simplices[k]
        var b = simplices[k - 2 if k % 3 == 2 else k + 1]
        var i = Int(min(a, b))
        others[filled[i]] = max(a, b)
        filled[i] += 1
    var got = List[Int32]()
    for i in range(n):  # small-loop(the points: their few edges put in order, repeats left out)
        for j in range(starts[i] + 1, starts[i + 1]):  # small-loop(a point's edges, by insertion)
            var x = others[j]
            var at = j
            while at > starts[i] and others[at - 1] > x:  # small-loop(the same)
                others[at] = others[at - 1]
                at -= 1
            others[at] = x
        for j in range(starts[i], starts[i + 1]):  # small-loop(a point's edges)
            if j == starts[i] or others[j] != others[j - 1]:
                got.append(Int32(i))
                got.append(others[j])
    return got^


def _far_end(p: Int, q: Int, v: Int, points: Span[Float64, _], vertices: Span[Float64, _], c0: D64, c1: D64, reach: D64,
             furthest: Bool) -> Tuple[Float64, Float64]:
    """The far end of the ridge between the points p and q that ends at the vertex v (module note)."""
    var px = dw(points[2 * p])
    var py = dw(points[2 * p + 1])
    var qx = dw(points[2 * q])
    var qy = dw(points[2 * q + 1])
    var tx = dsub(qx, px)
    var ty = dsub(qy, py)
    var size = dsqrt(dadd(dmul(tx, tx), dmul(ty, ty)))
    var nx = dneg(ddiv(ty, size))
    var ny = ddiv(tx, size)
    var mx = dsub(dmul(D64_HALF, dadd(px, qx)), c0)
    var my = dsub(dmul(D64_HALF, dadd(py, qy)), c1)
    var side = dadd(dmul(mx, nx), dmul(my, ny))
    var sign = D64_ZERO if deq(side, D64_ZERO) else (dneg(D64_ONE) if dlt(side, D64_ZERO) else D64_ONE)
    if furthest:
        sign = dneg(sign)
    var far = dmul(sign, reach)
    return (dv(dadd(dw(vertices[2 * v]), dmul(far, nx))), dv(dadd(dw(vertices[2 * v + 1]), dmul(far, ny))))


struct VoronoiLines(Movable):
    """The segments of a diagram: those between two vertices, and those that go on to infinity, each cut at its far end; and the
    number of the ridge each segment is."""
    var finite: List[Float64]
    var infinite: List[Float64]
    var finite_ridges: List[Int32]
    var infinite_ridges: List[Int32]

    def __init__(out self, points: Span[Float64, _], n: Int, vertices: Span[Float64, _], nv: Int, ridge_points: Span[Int32, _],
                 ridge_vertices: Span[Int32, _], starts: Span[Int32, _], ridges: Int, box: Box, furthest: Bool) raises:
        self.finite = List[Float64]()
        self.infinite = List[Float64]()
        self.finite_ridges = List[Int32]()
        self.infinite_ridges = List[Int32]()
        var a = List[Int]()
        var which = List[Int]()
        for k in range(ridges):  # small-loop(once a picture: the ridges sorted into the two kinds)
            var at = Int(starts[k])
            if at < 0 or Int(starts[k + 1]) != at + 2 or at + 2 > len(ridge_vertices):
                raise Error("ValueError: mojolearn.spatial.voronoi_plot_2d: Voronoi diagram is not 2-D: a ridge has "
                            + String(Int(starts[k + 1]) - at) + " vertices, not 2")
            var v = Int(ridge_vertices[at])
            var w = Int(ridge_vertices[at + 1])
            for i in range(2):  # small-loop(the ridge's points)
                if ridge_points[2 * k + i] < 0 or Int(ridge_points[2 * k + i]) >= n:
                    raise Error("ValueError: mojolearn.spatial.voronoi_plot_2d: a ridge names a point that is not one of the " + String(n))
            if v >= nv or w >= nv or (v < 0 and w < 0):
                raise Error("ValueError: mojolearn.spatial.voronoi_plot_2d: a ridge has no vertex of the " + String(nv))
            if v >= 0 and w >= 0:
                self.finite_ridges.append(Int32(k))
                self.finite.append(vertices[2 * v])
                self.finite.append(vertices[2 * v + 1])
                self.finite.append(vertices[2 * w])
                self.finite.append(vertices[2 * w + 1])
            else:
                self.infinite_ridges.append(Int32(k))
                a.append(max(v, w))
                which.append(k)
        var wide = dsub(box.high[0], box.low[0])
        var tall = dsub(box.high[1], box.low[1])
        var long = wide if dgt(wide, tall) else tall
        var short = tall if dgt(wide, tall) else wide
        var reach = dmul(long, dabs(ddiv(long, short)))
        var c0 = box.mean[0]
        var c1 = box.mean[1]
        var got = List[Float64](length=4 * len(a), fill=0.0)

        def one(k: Int) {mut got, imm a, imm which, imm points, imm vertices, imm ridge_points, imm c0, imm c1, imm reach, imm furthest}:
            var far = _far_end(Int(ridge_points[2 * which[k]]), Int(ridge_points[2 * which[k] + 1]), a[k], points, vertices, c0, c1,
                               reach, furthest)
            got[4 * k] = vertices[2 * a[k]]
            got[4 * k + 1] = vertices[2 * a[k] + 1]
            got[4 * k + 2] = far[0]
            got[4 * k + 3] = far[1]

        host_items(one, len(a), 32 * len(a))
        self.infinite = got^
