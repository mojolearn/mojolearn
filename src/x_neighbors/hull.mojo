# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CONVEX HULL IN ANY DIMENSION, WITH EXACT SIGNS (lane w780, 2026-12-23; its device form and the exact tests of corners
and edges lane w781): scipy.spatial `ConvexHull`, `Delaunay` and `Voronoi`.

WHY BESIDE x_neighbors/spatial_par.mojo. That body answers another question: the EDGES of the Delaunay subdivision of
float32 points in the plane or in space (`spatial_neighbors`), where the chords of cocircular points are no edges. Here the
answer is simplices with their neighbours, hyperplanes and volumes, of float64 points in any dimension of two or more, a
cocircular polygon triangulated as Qhull triangulates it.

ONE HULL. The points are inserted one at a time in a fixed shuffled order (the randomized incremental hull with
Quickhull's outside sets, Barber, Dobkin and Huhdanpaa 1996): a point outside some facet takes the place of every facet it
sees, a new facet standing on each ridge between a seen and an unseen one. The Delaunay triangulation is the lower hull
of the points lifted to the paraboloid sum x_j^2, made with one added point at infinity above it: the facets without that
point are the simplices, those with it the convex hull's facets. With the point at infinity below it (`furthest_site`) the
facets without it are the upper hull: the simplices whose spheres hold every point.

THE COLUMNS. The CPU column runs the insertion. A GPU column finds the same facets in rounds, every ridge of a round at once
(x_neighbors/hull_dev.mojo, up to HULL_DEVICE_DIM dimensions). Both decide by the exact signs of
x_neighbors/hull_points.mojo, so a point on a facet's plane is no more outside it than one below, and the facets, their
corners' places included, are the same.

THE ANSWER is put together from the facets on the host of every library, and a GPU library's entry says so: its numbers
(normals, volumes, circumcenters) are float64, which not every GPU computes, with every product rounded by itself
(`identical_mul64`), so every CPU gives the same bits. No state."""
from std.math import sqrt
from checks.numerics import identical_mul64
from cluster.impl.detail.host_rng import HostRng
from core.host_column import host_items
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from x_neighbors.hull_points import HullPoints, HULL_NONE
from x_neighbors.hull_dev import hull_device_facets, HULL_DEVICE_DIM

comptime HULL_FEW_TEXT = "RuntimeError: QH6214 qhull input error: not enough points to construct initial simplex (the points span fewer dimensions than they have)"


def hull_on_device(dim: Int) -> Bool:
    """Whether this library finds a hull in `dim` dimensions (a lifted set's: one more than its points) on its device."""
    return not MEMBER_ROUTE_COLUMN_HOST and dim <= HULL_DEVICE_DIM


def det64(mut a: List[Float64], n: Int) -> Float64:
    """The determinant of the n x n matrix in `a` (overwritten), by elimination with row pivots (the first largest)."""
    var det = 1.0
    for k in range(n):
        var pivot = k
        for r in range(k + 1, n):
            if abs(a[r * n + k]) > abs(a[pivot * n + k]):
                pivot = r
        if a[pivot * n + k] == 0.0:
            return 0.0
        if pivot != k:
            for c in range(n):
                var swapped = a[k * n + c]
                a[k * n + c] = a[pivot * n + c]
                a[pivot * n + c] = swapped
            det = -det
        det = identical_mul64(det, a[k * n + k])
        for r in range(k + 1, n):
            var scale = a[r * n + k] / a[k * n + k]
            for c in range(k + 1, n):
                a[r * n + c] -= identical_mul64(scale, a[k * n + c])
    return det


struct FacetPlane(Copyable, Movable):
    """A facet's float64 plane: the outward normal, what a test against it can be wrong by per unit of the point's size,
    the finite corner a test starts from, and the sign (1 or -1) of the exact determinant outside."""
    var normal: List[Float64]
    var slack: Float64
    var foot: Int32
    var turn: Int

    def __init__(out self):
        self.normal = List[Float64]()
        self.slack = 0.0
        self.foot = HULL_NONE
        self.turn = 1


def plane_side(pts: HullPoints, vert: List[Int32], plane: FacetPlane, f: Int, p: Int) -> Int:
    """1 when point p is outside facet f (`vert`: `dim` corners each), 0 on its plane, -1 inside."""
    var dim = pts.dim
    for t in range(dim):
        if Int(vert[f * dim + t]) == p:
            return 0
    var foot = Int(plane.foot)
    var value = 0.0
    var reach = 0.0
    if p == pts.n:
        value = plane.normal[dim - 1] if pts.pole > 0 else -plane.normal[dim - 1]
        reach = 1.0
    else:
        for c in range(dim):
            var a = pts.near[p * dim + c]
            var b = pts.near[foot * dim + c]
            value += identical_mul64(plane.normal[c], a - b)
            reach += abs(a) + abs(b)
    var room = identical_mul64(plane.slack, reach)
    # (a NaN, an overflow or an underflow of the bound falls through to the exact sign)
    if room > 1e-280 and room < 1e280:
        if value > room:
            return 1
        if value < -room:
            return -1
    var ids = List[Int32](capacity=dim + 1)
    ids.append(plane.foot)
    for t in range(dim):
        var w = vert[f * dim + t]
        if w != plane.foot:
            ids.append(w)
    ids.append(Int32(p))
    return pts.exact_sign(ids, dim) * plane.turn


def facet_plane(pts: HullPoints, vert: List[Int32], first: List[Int32], f: Int) -> FacetPlane:
    """The plane of facet f, and which side of it is outside: the starting simplex `first` is inside."""
    var dim = pts.dim
    var plane = FacetPlane()
    plane.foot = vert[f * dim]
    if Int(plane.foot) == pts.n:
        plane.foot = vert[f * dim + 1]
    var foot = Int(plane.foot)
    var rows = List[Float64](capacity=(dim - 1) * dim)
    var size = 1.0
    for t in range(dim):
        var w = Int(vert[f * dim + t])
        if w == foot:
            continue
        var reach = 0.0
        for c in range(dim):
            if w == pts.n:
                rows.append(Float64(pts.pole) if c == dim - 1 else 0.0)
                reach = 1.0
            else:
                var a = pts.near[w * dim + c]
                var b = pts.near[foot * dim + c]
                rows.append(a - b)
                reach += abs(a) + abs(b)
        size = identical_mul64(size, reach)
    var minor = List[Float64](length=max((dim - 1) * (dim - 1), 1), fill=0.0)
    for c in range(dim):
        for r in range(dim - 1):
            var to = 0
            for t in range(dim):
                if t != c:
                    minor[r * (dim - 1) + to] = rows[r * dim + t]
                    to += 1
        var d = det64(minor, dim - 1)
        plane.normal.append(d if (dim - 1 + c) % 2 == 0 else -d)
    # elimination of a matrix of order dim errs by less than 64 dim^3 4^dim rounding units of the rows' sizes
    var worst = 1.4210854715202004e-14 * Float64(dim * dim * dim)
    for _ in range(dim):
        worst *= 4.0
    plane.slack = identical_mul64(worst, size)
    for k in range(len(first)):
        var s = plane_side(pts, vert, plane, f, Int(first[k]))
        if s != 0:
            if s > 0:
                plane.turn = -1
                for c in range(dim):
                    plane.normal[c] = -plane.normal[c]
            break
    return plane^


struct Hull(Movable):
    """The facets: `dim` point numbers each, the facet across the ridge opposite each, the plane, and whether the facet
    still stands."""
    var pts: HullPoints
    var dim: Int
    var vert: List[Int32]
    var nbr: List[Int32]
    var planes: List[FacetPlane]
    var stands: List[Bool]
    var first: List[Int32]  # the starting simplex

    def __init__(out self, var pts: HullPoints, skipped: List[Bool]) raises:
        """The whole hull (module note) of the points not `skipped` (empty: of all)."""
        self.dim = pts.dim
        self.pts = pts^
        self.vert = List[Int32]()
        self.nbr = List[Int32]()
        self.planes = List[FacetPlane]()
        self.stands = List[Bool]()
        self.first = List[Int32]()
        var n = self.pts.n
        # the fixed shuffled order
        var rng = HostRng(UInt64(0))
        var order = List[Int32](capacity=n)
        for i in range(n):
            if len(skipped) == 0 or not skipped[i]:
                order.append(Int32(i))
        for i in range(len(order) - 1, 0, -1):
            var j = rng.next_index(i + 1)
            var swapped = order[i]
            order[i] = order[j]
            order[j] = swapped
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            if hull_on_device(self.dim):
                if not hull_device_facets(self.pts, order, self.first, self.vert, self.nbr):
                    raise Error(HULL_FEW_TEXT)
                self._planes_of()
                return
        self._insert(order)

    def _planes_of(mut self):
        """The planes of facets a device found, over the host's cores."""
        var count = len(self.vert) // self.dim
        self.stands = List[Bool](length=count, fill=True)
        var planes = List[FacetPlane](length=count, fill=FacetPlane())
        var dst = planes.unsafe_ptr()
        ref pts = self.pts
        ref vert = self.vert
        ref first = self.first

        def one(f: Int) {imm pts, imm vert, imm first, imm dst}:
            dst[f] = facet_plane(pts, vert, first, f)

        host_items(one, count, count * self.dim * self.dim * self.dim * self.dim)
        self.planes = planes^

    def _insert(mut self, order: List[Int32]) raises:
        """The insertion: serial by nature, each point works on the hull the points before it left."""
        var n = self.pts.n
        var dim = self.dim
        var used = len(order)
        # a starting simplex: the first points of that order that span the space (a lifted set: the given space and the
        # point at infinity)
        for q in range(used):
            if len(self.first) == self.pts.given + 1:
                break
            if len(self.first) == 0 or self.pts.spans(self.first, Int(order[q])):
                self.first.append(order[q])
        if len(self.first) < self.pts.given + 1:
            raise Error(HULL_FEW_TEXT)
        if self.pts.lifted:
            self.first.append(Int32(n))
        for f in range(dim + 1):  # facet f: every point but the f-th
            for k in range(dim + 1):
                if k != f:
                    self.vert.append(self.first[k])
                    self.nbr.append(Int32(k))
            self._finish_facet()
        var owner = List[Int32](length=n, fill=HULL_NONE)  # the facet whose outside set a point is in
        var after = List[Int32](length=n, fill=HULL_NONE)  # the next point of that set
        var head = List[Int32](length=dim + 1, fill=HULL_NONE)
        for q in range(used):
            var p = Int(order[q])
            if self._is_first(p):
                continue
            for f in range(dim + 1):
                if self.side(f, p) > 0:
                    owner[p] = Int32(f)
                    after[p] = head[f]
                    head[f] = Int32(p)
                    break
        var seen = List[Int32](length=dim + 1, fill=HULL_NONE)  # the point that saw a facet
        var made = List[Int32](length=(dim + 1) * dim, fill=HULL_NONE)  # the new facet on a horizon ridge
        for q in range(used):
            var p = Int(order[q])
            if owner[p] == HULL_NONE:
                continue
            # every facet p sees, from the one that holds it
            var visible = List[Int32]()
            visible.append(owner[p])
            seen[Int(owner[p])] = Int32(p)
            var begin = len(self.stands)
            var at = 0
            while at < len(visible):
                var f = Int(visible[at])
                at += 1
                for k in range(dim):
                    var g = Int(self.nbr[f * dim + k])
                    if seen[g] == Int32(p):
                        continue
                    if self.side(g, p) > 0:
                        seen[g] = Int32(p)
                        visible.append(Int32(g))
                        continue
                    # a ridge of the horizon: the new facet has p in place of f's k-th point
                    var fresh = len(self.stands)
                    made[f * dim + k] = Int32(fresh)
                    for t in range(dim):
                        var corner = self.vert[f * dim + t]
                        self.vert.append(Int32(p) if t == k else corner)
                        self.nbr.append(Int32(g) if t == k else HULL_NONE)
                        made.append(HULL_NONE)
                    for t in range(dim):
                        if self.nbr[g * dim + t] == Int32(f):
                            self.nbr[g * dim + t] = Int32(fresh)
                    self._finish_facet()
                    head.append(HULL_NONE)
                    seen.append(HULL_NONE)
            # the new facets' neighbours among themselves: around the ridge's edge through the seen facets
            for at_seen in range(len(visible)):
                var f = Int(visible[at_seen])
                for k in range(dim):
                    var fresh = made[f * dim + k]
                    if fresh == HULL_NONE:
                        continue
                    for m in range(dim):
                        if m == k:
                            continue
                        var cur = f
                        var leave = m  # the place of the point the next ridge leaves out
                        var stay = self.vert[f * dim + k]  # the point the ridge after it leaves out
                        while made[cur * dim + leave] == HULL_NONE:
                            var g = Int(self.nbr[cur * dim + leave])
                            var fresh_point = HULL_NONE
                            var place = 0
                            for t in range(dim):
                                var w = self.vert[g * dim + t]
                                if w == stay:
                                    place = t
                                var shared = False
                                for s in range(dim):
                                    if self.vert[cur * dim + s] == w:
                                        shared = True
                                if not shared:
                                    fresh_point = w
                            cur = g
                            leave = place
                            stay = fresh_point
                        self.nbr[Int(fresh) * dim + m] = made[cur * dim + leave]
            # the seen facets go; the points outside them look for a new one
            for at_seen in range(len(visible)):
                var f = Int(visible[at_seen])
                self.stands[f] = False
                var w = head[f]
                while w != HULL_NONE:
                    var following = after[Int(w)]
                    owner[Int(w)] = HULL_NONE
                    if Int(w) != p:
                        for g in range(begin, len(self.stands)):
                            if self.side(g, Int(w)) > 0:
                                owner[Int(w)] = Int32(g)
                                after[Int(w)] = head[g]
                                head[g] = w
                                break
                    w = following

    def _is_first(self, p: Int) -> Bool:
        for k in range(len(self.first)):
            if Int(self.first[k]) == p:
                return True
        return False

    def _finish_facet(mut self):
        """The plane of the last facet written."""
        var plane = facet_plane(self.pts, self.vert, self.first, len(self.stands))
        self.planes.append(plane^)
        self.stands.append(True)

    def side(self, f: Int, p: Int) -> Int:
        """1 when point p is outside facet f, 0 on its plane, -1 inside."""
        return plane_side(self.pts, self.vert, self.planes[f], f, p)


# ---------------------------------------------------------------- the answers


def convex_hull_of(points: List[Float64], n: Int, d: Int) raises -> Hull:
    """The hull of the points with its corners alone as vertices. A point inside an edge or a face can become a vertex when
    it is inserted before the corners around it. A vertex is a corner exactly when the normals of its facets span the
    space (exact, in every dimension); the hull is made again without the others."""
    var hull = Hull(HullPoints(points, n, d, False, 1), List[Bool]())
    var facets = List[List[Int]]()  # the standing facets of each vertex
    for _ in range(n):
        facets.append(List[Int]())
    for f in range(len(hull.stands)):
        if hull.stands[f]:
            for t in range(d):
                facets[Int(hull.vert[f * d + t])].append(f)
    var inner = List[Bool](length=n, fill=False)
    var mark = inner.unsafe_ptr()

    def look(p: Int) {imm hull, imm facets, imm mark, imm d}:
        if len(facets[p]) > 0 and not hull.pts.normals_rank(hull.vert, facets[p], d):
            mark[p] = True

    host_items(look, n, len(hull.stands) * d * d * d * d)
    var skipped = List[Bool](length=n, fill=True)
    var again = False
    for p in range(n):
        if inner[p]:
            again = True
        elif len(facets[p]) > 0:
            skipped[p] = False
    if again:
        hull = Hull(HullPoints(points, n, d, False, 1), skipped)
    return hull^


def sorted_rows(rows: List[Int32], width: Int) -> List[Int]:
    """The row numbers of a table of `width` columns in lexicographic order (a merge sort, bottom up)."""
    var m = len(rows) // width if width > 0 else 0
    var order = List[Int](capacity=m)
    for i in range(m):
        order.append(i)
    var spare = order.copy()
    var run = 1
    while run < m:
        var lo = 0
        while lo < m:
            var middle = min(lo + run, m)
            var hi = min(lo + 2 * run, m)
            var a = lo
            var b = middle
            for k in range(lo, hi):
                var left = b >= hi
                if a < middle and b < hi:
                    left = True
                    for c in range(width):
                        var x = rows[order[a] * width + c]
                        var y = rows[order[b] * width + c]
                        if x != y:
                            left = x < y
                            break
                if left:
                    spare[k] = order[a]
                    a += 1
                else:
                    spare[k] = order[b]
                    b += 1
            lo = hi
        var kept = order^
        order = spare^
        spare = kept^
        run *= 2
    return order^


struct Simplices(Movable):
    """Facets in the answer's order: each row's points ascending, the rows in lexicographic order; `nbr` the row across
    from each point (-1 for none) and `facet` the hull's own number of each row."""
    var width: Int
    var count: Int
    var vert: List[Int32]
    var nbr: List[Int32]
    var facet: List[Int]

    def __init__(out self, hull: Hull, infinite: Bool):
        """The standing facets of `hull` without the point at infinity, or (`infinite`) those with it, that point left
        out."""
        var dim = hull.dim
        var n = hull.pts.n
        self.width = dim - 1 if infinite else dim
        var rows = List[Int32]()
        var across = List[Int32]()
        var ids = List[Int]()
        for f in range(len(hull.stands)):
            if not hull.stands[f]:
                continue
            var has = False
            for t in range(dim):
                if Int(hull.vert[f * dim + t]) == n:
                    has = True
            if has != infinite:
                continue
            var begin = len(rows)
            for t in range(dim):  # into place by point number
                var w = hull.vert[f * dim + t]
                if Int(w) == n:
                    continue
                rows.append(w)
                across.append(hull.nbr[f * dim + t])
                var k = len(rows) - 1
                while k > begin and rows[k - 1] > w:
                    rows[k] = rows[k - 1]
                    across[k] = across[k - 1]
                    rows[k - 1] = w
                    across[k - 1] = hull.nbr[f * dim + t]
                    k -= 1
            ids.append(f)
        self.count = len(ids)
        var order = sorted_rows(rows, self.width)
        var number = List[Int32](length=len(hull.stands), fill=HULL_NONE)
        for i in range(self.count):
            number[ids[order[i]]] = Int32(i)
        self.vert = List[Int32](capacity=len(rows))
        self.nbr = List[Int32](capacity=len(rows))
        self.facet = List[Int](capacity=self.count)
        for i in range(self.count):
            self.facet.append(ids[order[i]])
            for c in range(self.width):
                self.vert.append(rows[order[i] * self.width + c])
                self.nbr.append(number[Int(across[order[i] * self.width + c])])

    def place_of(self, row: Int, point: Int32) -> Int:
        """The column of a point in a row (-1: not there)."""
        for c in range(self.width):
            if self.vert[row * self.width + c] == point:
                return c
        return -1


struct HullAnswer(Movable):
    """ConvexHull's numbers beside its simplices."""
    var vertices: List[Int32]
    var equations: List[Float64]
    var area: Float64
    var volume: Float64

    def __init__(out self, hull: Hull, points: List[Float64], rows: Simplices):
        var dim = hull.dim
        var used = List[Bool](length=hull.pts.n, fill=False)
        for t in range(len(rows.vert)):
            used[Int(rows.vert[t])] = True
        self.vertices = List[Int32]()
        if dim == 2:
            # counterclockwise from the lowest number: its two edges, the one whose outside is on the right, then on
            # from each edge to the one across its far end
            var start = 0
            while not used[start]:
                start += 1
            var at = Int32(start)
            var row = 0
            for i in range(rows.count):
                var c = rows.place_of(i, at)
                if c < 0:
                    continue
                var other = Int(rows.vert[2 * i + 1 - c])
                ref plane = hull.planes[rows.facet[i]]
                var dx = hull.pts.near[other * 2] - hull.pts.near[start * 2]
                var dy = hull.pts.near[other * 2 + 1] - hull.pts.near[start * 2 + 1]
                # the outward normal turned a quarter to the left is the way counterclockwise
                if identical_mul64(-plane.normal[1], dx) + identical_mul64(plane.normal[0], dy) > 0.0:
                    row = i
                    break
            while True:
                self.vertices.append(at)
                var c = rows.place_of(row, at)
                at = rows.vert[2 * row + 1 - c]
                row = Int(rows.nbr[2 * row + c])
                if Int(at) == start:
                    break
        else:
            for p in range(hull.pts.n):
                if used[p]:
                    self.vertices.append(Int32(p))
        self.equations = List[Float64](capacity=rows.count * (dim + 1))
        var under = 1.0  # (dim - 1)!
        for k in range(2, dim):
            under *= Float64(k)
        self.area = 0.0
        self.volume = 0.0
        for i in range(rows.count):
            ref plane = hull.planes[rows.facet[i]]
            var square = 0.0
            for c in range(dim):
                square += identical_mul64(plane.normal[c], plane.normal[c])
            var length = sqrt(square)
            var offset = 0.0
            var height = 0.0  # the facet's plane above the first point, times `length`
            var foot = Int(plane.foot)
            for c in range(dim):
                var unit = plane.normal[c] / length
                self.equations.append(unit)
                offset -= identical_mul64(unit, points[foot * dim + c])
                height += identical_mul64(plane.normal[c], hull.pts.near[foot * dim + c])
            self.equations.append(offset)
            self.area += length / under
            self.volume += height / (under * Float64(dim))


def orient_plane_rows(hull: Hull, mut rows: Simplices):
    """The triangles of a plane triangulation counterclockwise, as SciPy gives them: the last two points of a clockwise
    row (and what lies across from them) change places. The sign is exact."""
    for i in range(rows.count):
        var ids: List[Int32] = [rows.vert[3 * i], rows.vert[3 * i + 1], rows.vert[3 * i + 2]]
        if hull.pts.exact_sign(ids, 2) < 0:
            var w = rows.vert[3 * i + 1]
            rows.vert[3 * i + 1] = rows.vert[3 * i + 2]
            rows.vert[3 * i + 2] = w
            w = rows.nbr[3 * i + 1]
            rows.nbr[3 * i + 1] = rows.nbr[3 * i + 2]
            rows.nbr[3 * i + 2] = w


struct PointLists(Movable):
    """A list per point: `items` of point p at indptr[p] .. indptr[p + 1]."""
    var indptr: List[Int32]
    var items: List[Int32]

    def __init__(out self):
        self.indptr = List[Int32]()
        self.items = List[Int32]()


def simplices_of_points(n: Int, rows: Simplices) -> PointLists:
    """The simplices that hold each point, ascending."""
    var got = PointLists()
    got.indptr = List[Int32](length=n + 1, fill=Int32(0))
    for t in range(len(rows.vert)):
        got.indptr[Int(rows.vert[t]) + 1] += 1
    for p in range(n):
        got.indptr[p + 1] += got.indptr[p]
    var fill = got.indptr.copy()
    got.items = List[Int32](length=len(rows.vert), fill=Int32(0))
    for t in range(len(rows.vert)):
        var p = Int(rows.vert[t])
        got.items[Int(fill[p])] = Int32(t // rows.width)
        fill[p] += 1
    return got^


def neighbours_of_points(n: Int, rows: Simplices, holds: PointLists) -> PointLists:
    """Delaunay's `vertex_neighbor_vertices`: the points that share a simplex with each point, ascending."""
    var got = PointLists()
    got.indptr = List[Int32](length=n + 1, fill=Int32(0))
    var last = List[Int32](length=n, fill=HULL_NONE)
    for p in range(n):
        var begin = len(got.items)
        for t in range(Int(holds.indptr[p]), Int(holds.indptr[p + 1])):
            var i = Int(holds.items[t])
            for c in range(rows.width):
                var w = rows.vert[i * rows.width + c]
                if Int(w) == p or last[Int(w)] == Int32(p):
                    continue
                last[Int(w)] = Int32(p)
                got.items.append(w)
                var k = len(got.items) - 1  # into its place
                while k > begin and got.items[k - 1] > w:
                    got.items[k] = got.items[k - 1]
                    k -= 1
                got.items[k] = w
        got.indptr[p + 1] = Int32(len(got.items))
    return got^


struct VoronoiAnswer(Movable):
    """scipy.spatial.Voronoi's numbers: the vertices (count x d), the ridges (their two points, and their vertices as lists
    with -1 for one at infinity) and each point's region as such a list."""
    var vertices: List[Float64]
    var ridge_points: List[Int32]
    var ridges: PointLists
    var regions: PointLists

    def __init__(out self):
        self.vertices = List[Float64]()
        self.ridge_points = List[Int32]()
        self.ridges = PointLists()
        self.regions = PointLists()


def _center(points: List[Float64], d: Int, rows: Simplices, i: Int, mut dst: List[Float64]):
    """The circumcenter of simplex i, appended: x_0 + y with 2 (x_r - x_0) . y = |x_r - x_0|^2, by elimination with row
    pivots."""
    var a = List[Float64](length=d * (d + 1), fill=0.0)
    var foot = Int(rows.vert[i * (d + 1)])
    for r in range(d):
        var w = Int(rows.vert[i * (d + 1) + r + 1])
        var square = 0.0
        for c in range(d):
            var gap = points[w * d + c] - points[foot * d + c]
            a[r * (d + 1) + c] = 2.0 * gap
            square += identical_mul64(gap, gap)
        a[r * (d + 1) + d] = square
    for k in range(d):
        var pivot = k
        for r in range(k + 1, d):
            if abs(a[r * (d + 1) + k]) > abs(a[pivot * (d + 1) + k]):
                pivot = r
        for c in range(d + 1):
            var swapped = a[k * (d + 1) + c]
            a[k * (d + 1) + c] = a[pivot * (d + 1) + c]
            a[pivot * (d + 1) + c] = swapped
        for r in range(k + 1, d):
            var scale = a[r * (d + 1) + k] / a[k * (d + 1) + k]
            for c in range(k, d + 1):
                a[r * (d + 1) + c] -= identical_mul64(scale, a[k * (d + 1) + c])
    var y = List[Float64](length=d, fill=0.0)
    for back in range(d):
        var r = d - 1 - back
        var s = a[r * (d + 1) + d]
        for c in range(r + 1, d):
            s -= identical_mul64(a[r * (d + 1) + c], y[c])
        y[r] = s / a[r * (d + 1) + r]
    for c in range(d):
        dst.append(points[foot * d + c] + y[c])


def _around(rows: Simplices, start: Int, p: Int32, q: Int32, begin_at: Int32, plane: Bool, mut ring: List[Int]) -> Bool:
    """The simplices around a point of the plane (`plane`: p) or an edge p q of space, in the order one passes from each to
    the next through a side that holds it, from `start` away from the point `begin_at`; whether they close a ring (else
    they end at the hull)."""
    ring.clear()
    var cur = start
    var leave = begin_at  # the point whose opposite side is passed next
    while True:
        ring.append(cur)
        var following = Int(rows.nbr[cur * rows.width + rows.place_of(cur, leave)])
        if following < 0:
            return False
        if following == start:
            return True
        # the point of the present simplex that is neither held nor left is left next
        var next_leave = leave
        for c in range(rows.width):
            var w = rows.vert[cur * rows.width + c]
            if w != p and (plane or w != q) and w != leave:
                next_leave = w
        cur = following
        leave = next_leave


def _facets_at(hull: Hull, rows: Simplices, both: List[Int], p: Int32, q: Int32, mut facets: List[Int]):
    """The lifted hull's facets that hold p and q: the simplices `both`, and beyond each side of theirs that holds both and
    has no simplex across, the facet with the point at infinity."""
    var dim = hull.dim
    facets.clear()
    for s in range(len(both)):
        var i = both[s]
        var f = rows.facet[i]
        facets.append(f)
        for c in range(rows.width):
            var w = rows.vert[i * rows.width + c]
            if w == p or w == q or rows.nbr[i * rows.width + c] >= 0:
                continue
            for t in range(dim):
                if hull.vert[f * dim + t] == w:
                    facets.append(Int(hull.nbr[f * dim + t]))


def voronoi_of(hull: Hull, points: List[Float64], n: Int, d: Int, rows: Simplices, holds: PointLists) -> VoronoiAnswer:
    """The diagram of the triangulation `rows`: a vertex a set of simplices on one sphere (joined where a simplex's
    opposite point lies on its neighbour's sphere, by the hull's exact signs), numbered by its lowest simplex; a ridge a
    pair of points that is an edge of the subdivision, the pairs in lexicographic order; a region a point's vertices. In
    the plane a region's vertices, and in space a ridge's, stand in their order around it; else ascending; -1 first.

    A pair is an edge of the subdivision, and its ridge has an extent of d - 1 dimensions, exactly when the normals of the
    lifted hull's facets around it span d directions (`HullPoints.normals_rank`, exact in every dimension): the facets
    around a chord of points on one sphere lie in fewer."""
    var got = VoronoiAnswer()
    var width = rows.width
    var group = List[Int32](capacity=rows.count)
    for i in range(rows.count):
        group.append(Int32(i))
    for i in range(rows.count):
        for c in range(width):
            var g = Int(rows.nbr[i * width + c])
            if g <= i:
                continue
            # the point of g that i does not hold
            var far = rows.vert[g * width]
            for t in range(width):
                if rows.place_of(i, rows.vert[g * width + t]) < 0:
                    far = rows.vert[g * width + t]
            if hull.side(rows.facet[i], Int(far)) == 0:
                var a = i
                var b = g
                while Int(group[a]) != a:
                    a = Int(group[a])
                while Int(group[b]) != b:
                    b = Int(group[b])
                if a < b:
                    group[b] = Int32(a)
                else:
                    group[a] = Int32(b)
    var number = List[Int32](length=rows.count, fill=HULL_NONE)
    var count = Int32(0)
    for i in range(rows.count):  # a group's root is its lowest simplex
        var a = i
        while Int(group[a]) != a:
            a = Int(group[a])
        if number[a] == HULL_NONE:
            number[a] = count
            count += 1
            _center(points, d, rows, a, got.vertices)
        number[i] = number[a]
    got.ridges.indptr.append(Int32(0))
    got.regions.indptr.append(Int32(0))
    var near = neighbours_of_points(n, rows, holds)
    var ring = List[Int]()
    var list = List[Int32]()
    var facets = List[Int]()
    for p in range(n):
        for t in range(Int(near.indptr[p]), Int(near.indptr[p + 1])):
            var q = near.items[t]
            if Int(q) < p:
                continue
            # the simplices that hold both
            var both = List[Int]()
            var open = False
            for s in range(Int(holds.indptr[p]), Int(holds.indptr[p + 1])):
                var i = Int(holds.items[s])
                if rows.place_of(i, q) < 0:
                    continue
                both.append(i)
                for c in range(width):
                    var w = rows.vert[i * width + c]
                    if Int(w) != p and w != q and rows.nbr[i * width + c] < 0:
                        open = True
            _facets_at(hull, rows, both, Int32(p), q, facets)
            if not hull.pts.normals_rank(hull.vert, facets, d):
                continue
            if d == 3:
                # around the edge; an open fan is walked from its end
                var i = both[0]
                var leave = HULL_NONE
                for c in range(width):
                    var w = rows.vert[i * width + c]
                    if Int(w) != p and w != q:
                        leave = w
                if not _around(rows, i, Int32(p), q, leave, False, ring):
                    var end = ring[len(ring) - 1]
                    for c in range(width):  # back from the end, away from its hull side
                        var w = rows.vert[end * width + c]
                        if Int(w) != p and w != q and rows.nbr[end * width + c] >= 0:
                            leave = w
                    _ = _around(rows, end, Int32(p), q, leave, False, ring)
                both = ring.copy()
            _vertex_list(number, both, open, d == 3, list)
            got.ridge_points.append(Int32(p))
            got.ridge_points.append(q)
            got.ridges.items.extend(list.copy())
            got.ridges.indptr.append(Int32(len(got.ridges.items)))
        var all = List[Int]()
        var open = False
        for s in range(Int(holds.indptr[p]), Int(holds.indptr[p + 1])):
            var i = Int(holds.items[s])
            all.append(i)
            for c in range(width):
                if Int(rows.vert[i * width + c]) != p and rows.nbr[i * width + c] < 0:
                    open = True
        if d == 2 and len(all) > 0:
            var i = all[0]
            var leave = HULL_NONE
            for c in range(width):
                if Int(rows.vert[i * width + c]) != p:
                    leave = rows.vert[i * width + c]
            if not _around(rows, i, Int32(p), HULL_NONE, leave, True, ring):
                var end = ring[len(ring) - 1]
                for c in range(width):
                    if Int(rows.vert[end * width + c]) != p and rows.nbr[end * width + c] >= 0:
                        leave = rows.vert[end * width + c]
                _ = _around(rows, end, Int32(p), HULL_NONE, leave, True, ring)
            all = ring.copy()
        _vertex_list(number, all, open, d == 2, list)
        got.regions.items.extend(list.copy())
        got.regions.indptr.append(Int32(len(got.regions.items)))
    return got^


def _vertex_list(number: List[Int32], simplices: List[Int], open: Bool, ordered: Bool, mut list: List[Int32]):
    """The different Voronoi vertices of some simplices: in the given order (`ordered`: around a point or an edge, where
    equal ones are next to each other), or ascending; -1 before them when the hull is reached."""
    list.clear()
    if open:
        list.append(HULL_NONE)
    var begin = len(list)
    for k in range(len(simplices)):
        var v = number[simplices[k]]
        var known = False
        for t in range(begin, len(list)):
            if list[t] == v:
                known = True
        if known:
            continue
        list.append(v)
        if not ordered:
            var at = len(list) - 1
            while at > begin and list[at - 1] > v:
                list[at] = list[at - 1]
                at -= 1
            list[at] = v
