# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CONVEX HULL IN ANY DIMENSION, WITH EXACT SIGNS (lane w780, 2026-12-23; its device form, the exact tests of corners
and edges and the answers on the device lane w781): scipy.spatial `ConvexHull`, `Delaunay` and `Voronoi`.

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
(x_neighbors/hull_dev.mojo), in any dimension. Both decide by the exact signs of x_neighbors/hull_points.mojo, so the facets, their corners' places included, are
the same. The points' preparation and the answers (x_neighbors/hull_tables.mojo) are one body, over the host's cores or a
thread per item. No state."""
from max.gpu.host import DeviceBuffer, DeviceContext
from std.memory import bitcast, unsafe_memcpy
from checks.numerics import identical_mul64
from core.fold_x_device import fold_x_store_into
from core.host_column import host_items
from core.hostptr import read_f32
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.shuffle_iterator import FeistelBijection
from core.soft_f64 import sf64_from_f32
from core.sparse_typed import group_stable
from core.transfer import transfer_download_list, transfer_upload_list
from x_neighbors.csgraph_dev import DevSorter
from core.member_dtypes import MEMBER_F64, MEMBER_I32
from x_neighbors.csgraph_run import CSG_TPB, _dev_ctx, _dev_scan, _dev_word, _blocks, _gid, _I32P, _U32P
from x_neighbors.lent_out import GraphLent
from x_neighbors.hull_dev import (
    HULL_FRAME_DIM, HullDevPoints, HullGiven, HullPart, _part_of, hull_device_facets, hull_unfit_kernel, hull_unfound_kernel,
)
from x_neighbors.hull_points import (
    HullPoints, HULL_FEW_TEXT, HULL_NONE, HULL_ORDER_SEED, HULL_OUTSIDE_TEXT, dual_cell, pow2_word, unit_shift,
)
from x_neighbors.hull_tables import (
    DelaunayAnswer, HalfspaceAnswer, HullAnswer, HullAt, HullExec, HullField, SphereAnswer, VoronoiAnswer, HULL_KIND_DELAUNAY,
    HULL_KIND_HULL, HULL_KIND_SEARCH, HULL_KIND_SPHERE, HULL_KIND_VORONOI, PARAM_WORDS, delaunay_answer, delaunay_edges, det_cell,
    halfspace_answer, hull_answer, scratch_words, search_answer, sphere_answer, tab_heavy, tab_item, voronoi_answer,
)

comptime _I64P = MutPointer[Int64, MutAnyOrigin]
comptime _U64P = MutPointer[UInt64, MutAnyOrigin]
#: `scratch_words` of the most dimensions whose scratch stands in a thread's own memory
comptime _SCRATCH = 2 * HULL_FRAME_DIM * HULL_FRAME_DIM + 2 * HULL_FRAME_DIM


# ---------------------------------------------------------------- the CPU column's insertion


struct FacetPlane(Copyable, Movable):
    """A facet's float64 plane, the CPU column's FILTER of the exact sign (never an answer: x_neighbors/hull_points.mojo's
    note): a positive multiple of the outward normal, what a test against it can be wrong by per unit of the point's size
    (0: no float test is taken), the finite corner a test starts from, and the sign (1 or -1) of the exact determinant
    outside. Host only: no kernel reaches this or the two functions below."""
    var normal: List[Float64]
    var slack: Float64
    var foot: Int32
    var turn: Int

    def __init__(out self):
        self.normal = List[Float64]()
        self.slack = 0.0
        self.foot = HULL_NONE
        self.turn = 1


@always_inline
def _near(pts: HullPoints, p: Int, c: Int) -> Float64:
    return bitcast[DType.float64](pts.near[p * pts.dim + c])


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
            var a = _near(pts, p, c)
            var b = _near(pts, foot, c)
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
    """The plane of facet f, and which side of it is outside: the starting simplex `first` is inside.

    THE ROWS AND THE BOUND (lane w794). The edges run from the facet's lowest corner to its others, ascending (one order
    whatever order the insertion left the corners in; `odd`: the exact test's own order, the first finite corner and then
    the others as they stand, is an odd number of exchanges away, which turns the normal over). Each edge is multiplied by
    the power of two that brings its size s = sum |a| + |b| (a, b: the two ends about the first point) into [1, 2): exact,
    and it leaves the normal a positive multiple of itself. Then every entry is below 2 and wrong by less than dim + 5
    units (u = 2^-53) from the ends' own rounding (a lifted set's last coordinate is a sum of `given` rounded squares);
    elimination with row pivots of an order n = dim - 1 gives the determinant of a matrix that is off by at most
    1.01 n^2 2^n u an entry more (the growth is at most 2^(n - 1)); a cofactor of such rows is below 2^(n - 1); so each
    cofactor is wrong by less than n^2 2^(n - 1) (1.01 n^2 2^n + dim + 5) u + n 2^n u, and a test's value by that times
    the point's size plus (dim + 3 + 2 dim) 2^dim u of it for its own differences, products and sums: together below
    dim^4 4^dim 2^-52 of the point's size. `slack` is 64 times that.
    Until lane w794 the rows kept their own sizes and the bound was the product of the sizes. That does not hold:
    elimination with row pivots is exact to rounding against the largest row only. The edges (t, 1, 1 + 2^-52),
    (0.75 t, 0, t), (0.625 t, 0, 0) with t = 2^-100 have the determinant 0.625 t^2; the elimination gives -0.75 t 2^-53,
    a value 2^47 times the true one and of the other sign, and 2^77 times the old bound of it."""
    var dim = pts.dim
    var plane = FacetPlane()
    plane.foot = vert[f * dim]
    var odd = False
    if Int(plane.foot) == pts.n:
        plane.foot = vert[f * dim + 1]
        odd = True
    var base = vert[f * dim]  # the lowest corner (the point at infinity has the highest number)
    for t in range(1, dim):
        base = min(base, vert[f * dim + t])
    var rows = List[Float64](length=(dim - 1) * dim, fill=0.0)
    var usable = True
    for t in range(dim):
        var w = vert[f * dim + t]
        var place = 0
        for s in range(dim):
            if vert[f * dim + s] < w:
                place += 1
                if s > t:
                    odd = not odd
        if place == 0:
            continue
        var at = (place - 1) * dim
        if Int(w) == pts.n:
            rows[at + dim - 1] = Float64(pts.pole)  # (of size 1 as it is)
            continue
        var reach = 0.0
        for c in range(dim):
            var a = _near(pts, Int(w), c)
            var b = _near(pts, Int(base), c)
            rows[at + c] = a - b
            reach += abs(a) + abs(b)
        var field = Int((bitcast[DType.uint64](reach) >> 52) & UInt64(0x7FF))
        if field >= 2046:  # an overflow or a NaN, or no power of two brings it below 2: the exact test alone
            usable = False
            continue
        var unit = bitcast[DType.float64](pow2_word(unit_shift(field)))
        for c in range(dim):
            rows[at + c] = identical_mul64(rows[at + c], unit)
    var minor = List[UInt64](length=max((dim - 1) * (dim - 1), 1), fill=UInt64(0))
    for c in range(dim):
        for r in range(dim - 1):
            var to = 0
            for t in range(dim):
                if t != c:
                    minor[r * (dim - 1) + to] = bitcast[DType.uint64](rows[r * dim + t])
                    to += 1
        var d = bitcast[DType.float64](det_cell(minor.unsafe_ptr(), dim - 1))
        plane.normal.append(d if ((dim - 1 + c) % 2 == 0) != odd else -d)
    _ = len(minor)  # (written through its address until here)
    var worst = 1.4210854715202004e-14 * Float64(dim * dim * dim * dim)  # 64 dim^4 2^-52
    for _ in range(dim):
        worst *= 4.0
    plane.slack = worst if usable else 0.0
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
    """The CPU column's hull of the points of `order`: `dim` point numbers a facet, the facet across the ridge opposite
    each, the plane, and whether the facet still stands."""
    var dim: Int
    var vert: List[Int32]
    var nbr: List[Int32]
    var planes: List[FacetPlane]
    var stands: List[Bool]
    var first: List[Int32]  # the starting simplex

    def __init__(out self, pts: HullPoints, order: List[Int32]) raises:
        """The insertion: serial by nature, each point works on the hull the points before it left."""
        self.dim = pts.dim
        self.vert = List[Int32]()
        self.nbr = List[Int32]()
        self.planes = List[FacetPlane]()
        self.stands = List[Bool]()
        self.first = List[Int32]()
        var n = pts.n
        var dim = pts.dim
        var used = len(order)
        # a starting simplex: the first points of that order that span the space (a lifted set: the given space and the
        # point at infinity)
        for q in range(used):
            if len(self.first) == pts.given + 1:
                break
            if len(self.first) == 0 or pts.spans(self.first, Int(order[q])):
                self.first.append(order[q])
        if len(self.first) < pts.given + 1:
            raise Error(HULL_FEW_TEXT)
        if pts.lifted:
            self.first.append(Int32(n))
        for f in range(dim + 1):  # facet f: every point but the f-th
            for k in range(dim + 1):
                if k != f:
                    self.vert.append(self.first[k])
                    self.nbr.append(Int32(k))
            self._finish_facet(pts)
        # the first facet that each point is outside of, over the host's cores
        var began = List[Int32](length=used, fill=HULL_NONE)
        var pb = began.unsafe_ptr()
        ref here = self

        def look(q: Int) {imm here, imm pts, imm order, imm pb, imm dim}:
            for f in range(dim + 1):
                if here.side(pts, f, Int(order[q])) > 0:
                    pb[unsafe_offset=q] = Int32(f)
                    break

        host_items(look, used, 4 * used * dim * dim)
        var owner = List[Int32](length=n, fill=HULL_NONE)  # the facet whose outside set a point is in
        var after = List[Int32](length=n, fill=HULL_NONE)  # the next point of that set
        var head = List[Int32](length=dim + 1, fill=HULL_NONE)
        for q in range(used):  # the sets, as chains
            if began[q] != HULL_NONE:
                var p = Int(order[q])
                owner[p] = began[q]
                after[p] = head[Int(began[q])]
                head[Int(began[q])] = Int32(p)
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
                    if self.side(pts, g, p) > 0:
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
                    self._finish_facet(pts)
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
                            if self.side(pts, g, Int(w)) > 0:
                                owner[Int(w)] = Int32(g)
                                after[Int(w)] = head[g]
                                head[g] = w
                                break
                    w = following

    def _finish_facet(mut self, pts: HullPoints):
        """The plane of the last facet written."""
        var plane = facet_plane(pts, self.vert, self.first, len(self.stands))
        self.planes.append(plane^)
        self.stands.append(True)

    def side(self, pts: HullPoints, f: Int, p: Int) -> Int:
        """1 when point p is outside facet f, 0 or -1 when it is not (x_neighbors/hull_points.mojo's rule for a point on
        the plane of a facet with the point at infinity)."""
        var s = plane_side(pts, self.vert, self.planes[f], f, p)
        if s == 0 and pts.lifted:
            for t in range(self.dim):
                if Int(self.vert[f * self.dim + t]) == pts.n:
                    return 1 if pts.tie(self.vert, f, p, self.first) else 0
        return s

    def table(self, mut count: Int) -> List[Int32]:
        """The `count` standing facets as the table x_neighbors/hull_tables.mojo reads."""
        var number = List[Int32](length=len(self.stands), fill=HULL_NONE)
        count = 0
        for f in range(len(self.stands)):  # the running number
            if self.stands[f]:
                number[f] = Int32(count)
                count += 1
        var dim = self.dim
        var left = count
        var got = List[Int32](length=left * (2 * dim + 1), fill=Int32(0))
        var dst = got.unsafe_ptr()
        ref here = self

        def one(f: Int) {imm here, imm number, imm dst, imm dim, imm left}:
            var r = Int(number[f])
            if r < 0:
                return
            for t in range(dim):
                dst[unsafe_offset=r * dim + t] = here.vert[f * dim + t]
                dst[unsafe_offset=(left + r) * dim + t] = number[Int(here.nbr[f * dim + t])]
            dst[unsafe_offset=left * dim * 2 + r] = Int32(here.planes[f].turn)

        host_items(one, len(self.stands), len(self.stands) * dim)
        return got^


# ---------------------------------------------------------------- the steps of the answers: the CPU column


def _part[dt: DType, //](words: List[Scalar[dt]], at: Int, count: Int) -> List[Scalar[dt]]:
    """A copy of words[at .. at + count)."""
    var got = List[Scalar[dt]](unsafe_uninit_length=count)
    if count > 0:
        unsafe_memcpy(dest=got.unsafe_ptr(), src=words.unsafe_ptr().unsafe_offset(at), count=count)
    return got^


struct _TablesHost(HullExec, Movable):
    var at: HullAt
    var pts: HullPoints
    var points: List[UInt64]
    var table: List[Int32]
    var i32: List[Int32]
    var u: List[UInt64]
    var keys: List[UInt32]
    var vals: List[UInt32]

    def __init__(
        out self, var points: List[UInt64], n: Int, given: Int, lifted: Bool, pole: Int, kind: Int, take: Int
    ) raises:
        """`take`: how many of the points, the first ones, the hull is made of (`HullPoints.take`)."""
        self.pts = HullPoints(points, n, given, lifted, pole)
        self.pts.take = take
        self.points = points^
        self.at = HullAt(n, given, self.pts.dim, 0, kind, self.pts.count)
        self.table = List[Int32]()
        self.i32 = List[Int32]()
        self.u = List[UInt64]()
        self.keys = List[UInt32]()
        self.vals = List[UInt32]()
        self._find(False)

    def _find(mut self, wanted: Bool) raises:
        """The hull of the points in the fixed order, or (`wanted`) of those whose word in `one` is not 0, and the arenas
        for its facets."""
        var n = self.at.n
        var take = self.pts.take  # (n, but for `tsearch`'s queries: the order is that of the hull's own points)
        var order = List[Int32](length=take, fill=Int32(0))
        var po = order.unsafe_ptr()
        var place = FeistelBijection(take, HULL_ORDER_SEED)

        def put(i: Int) {imm place, imm po}:
            po[unsafe_offset=i] = Int32(place(i))

        host_items(put, take, 128 * take)
        if wanted:
            var kept = List[Int32](capacity=take)
            for i in range(take):  # packed: each place depends on the ones before
                if self.i32[self.at.one + Int(order[i])] != 0:
                    kept.append(order[i])
            order = kept^
        var hull = Hull(self.pts, order)
        var count = 0
        self.table = hull.table(count)
        self.at = HullAt(n, self.at.given, self.at.dim, count, self.at.kind, self.pts.count)
        self.i32 = List[Int32](length=self.at.ints, fill=Int32(0))
        self.u = List[UInt64](length=self.at.words, fill=UInt64(0))
        self.keys = List[UInt32](length=self.at.room, fill=UInt32(0))
        self.vals = List[UInt32](length=self.at.room, fill=UInt32(0))

    def places(self) -> HullAt:
        return self.at.copy()

    def run[STEP: Int](mut self, count: Int, a0: Int, a1: Int) raises:
        var at = self.at.copy()
        var pole = self.pts.pole
        var width = self.pts.most + 1
        var used = self.pts.count
        var all = len(self.pts.primes)
        var h = self.table.unsafe_ptr()
        var pi = self.i32.unsafe_ptr()
        var pu = self.u.unsafe_ptr()
        var pk = self.keys.unsafe_ptr()
        var pv = self.vals.unsafe_ptr()
        var px = self.points.unsafe_ptr()
        var pm = self.pts.mant.unsafe_ptr()
        var ps = self.pts.shift.unsafe_ptr()
        var pq = self.pts.primes.unsafe_ptr()
        var pp = self.pts.powers.unsafe_ptr()

        def one(t: Int) {
            imm at, imm a0, imm a1, imm pole, imm width, imm used, imm all, imm h, imm pi, imm pu, imm pk, imm pv, imm px,
            imm pm, imm ps, imm pq, imm pp
        }:
            comptime if tab_heavy(STEP):
                var a = List[UInt64](length=scratch_words(at.dim), fill=UInt64(0))
                tab_item[STEP](t, at, a0, a1, pole, width, used, all, h, pi, pu, pk, pv, px, pm, ps, pq, pp,
                               a.unsafe_ptr())
                _ = len(a)  # (the item works through its address until here)
            else:
                # (a light step uses no scratch: `u` stands in, in the untracked form, never read as scratch)
                tab_item[STEP](t, at, a0, a1, pole, width, used, all, h, pi, pu, pk, pv, px, pm, ps, pq, pp,
                               pu.unsafe_origin_cast[MutUntrackedOrigin]())

        comptime heavy = tab_heavy(STEP)
        host_items(one, count, count * (64 * at.dim * at.dim * at.dim if heavy else 4 * at.dim))

    def sort(mut self, count: Int, bound: Int) raises:
        if count == 0:
            return
        var by = List[Int32](length=count, fill=Int32(0))
        var what = List[Int32](length=count, fill=Int32(0))
        var pb = by.unsafe_ptr()
        var pw = what.unsafe_ptr()
        var pk = self.keys.unsafe_ptr()
        var pv = self.vals.unsafe_ptr()

        def take(t: Int) {imm pb, imm pw, imm pk, imm pv}:
            pb[unsafe_offset=t] = Int32(pk[unsafe_offset=t])
            pw[unsafe_offset=t] = Int32(pv[unsafe_offset=t])

        host_items(take, count, count)
        var starts = List[Int32]()
        var order = List[Int32]()
        group_stable(bound, 2147483647, by, what, starts, order)

        def put(t: Int) {imm by, imm what, imm order, imm pk, imm pv}:
            var e = Int(order[t])
            pk[unsafe_offset=t] = UInt32(by[e])
            pv[unsafe_offset=t] = UInt32(what[e])

        host_items(put, count, count)

    def total(mut self, count: Int) raises -> Int:
        var run = 0
        for t in range(count):  # the running sum: each word is the sum of every one before it
            self.i32[self.at.pos + t] = Int32(run)
            run += Int(self.i32[self.at.mark + t])
        self.i32[self.at.pos + count] = Int32(run)
        return run

    def clear(mut self) raises:
        self.i32[self.at.word] = Int32(0)

    def word(mut self) raises -> Bool:
        return self.i32[self.at.word] != 0

    def ints(mut self, at: Int, count: Int) raises -> HullField[DType.int32]:
        return HullField[DType.int32](_part(self.i32, at, count))

    def numbers(mut self, at: Int, count: Int) raises -> HullField[DType.uint64]:
        return HullField[DType.uint64](_part(self.u, at, count))

    def set_int(mut self, at: Int, value: Int) raises:
        self.i32[at] = Int32(value)

    def put(mut self, at: Int, words: List[UInt64]) raises:
        for k in range(len(words)):  # small-loop(a call's own numbers: a center and a radius)
            self.u[at + k] = words[k]

    def again(mut self) raises:
        self._find(True)

    def unit(self) -> Int:
        return self.pts.low - 1075


# ---------------------------------------------------------------- a GPU column


def tab_kernel[STEP: Int, HELD: Bool](
    count: Int64, begin: Int64, a0: Int64, a1: Int64, n: Int32, given: Int32, dim: Int32, f: Int32, kind: Int32, pole: Int32,
    width: Int32, used: Int32, all: Int32, h: _I32P, i32: _I32P, u: _U64P, keys: _U32P, vals: _U32P, points: _U64P,
    mant: _I64P, shift: _I32P, primes: _U64P, powers: _U64P, work: _U64P,
):
    """The items begin .. begin + count - 1 of a step; a heavy one's scratch in the thread's own memory (`HELD`) or in its
    part of `work` (x_neighbors/hull_dev.mojo's note)."""
    var thread = _gid()
    if thread >= Int(count):
        return
    var t = Int(begin) + thread
    var at = HullAt(Int(n), Int(given), Int(dim), Int(f), Int(kind), Int(used))
    comptime if tab_heavy(STEP) and not HELD:
        tab_item[STEP](t, at, Int(a0), Int(a1), Int(pole), Int(width), Int(used), Int(all), h, i32, u, keys, vals,
                       points, mant, shift, primes, powers, _part_of(work, thread, scratch_words(Int(dim))))
    elif tab_heavy(STEP):
        var a = Array[UInt64, _SCRATCH](fill=UInt64(0))
        tab_item[STEP](t, at, Int(a0), Int(a1), Int(pole), Int(width), Int(used), Int(all), h, i32, u, keys, vals,
                       points, mant, shift, primes, powers, a.unsafe_ptr())
        _ = a[0]  # (the thread's own words, read through the pointer until here)
    else:
        tab_item[STEP](t, at, Int(a0), Int(a1), Int(pole), Int(width), Int(used), Int(all), h, i32, u, keys, vals,
                       points, mant, shift, primes, powers, u)


struct _TablesDevice(HullExec, Movable):
    var ctx: DeviceContext
    var at: HullAt
    var dev: HullDevPoints
    var table: DeviceBuffer[DType.int32]
    var i32: DeviceBuffer[DType.int32]
    var step_word: DeviceBuffer[DType.int32]  # a view of the int32 arena
    var u: DeviceBuffer[DType.uint64]
    var keys: DeviceBuffer[DType.uint32]
    var vals: DeviceBuffer[DType.uint32]
    var sorter: DevSorter
    #: a call lent an array on the device: its tables stay there, in `stay`, in the order they are asked for
    var there: Bool
    var stay: GraphLent
    #: the first of the numbers `put` is given, where they lie on the device (a center, an interior point; else none)
    var aside: HullPart

    def __init__(
        out self, points: HullGiven, n: Int, given: Int, lifted: Bool, pole: Int, kind: Int, take: Int, dual: Bool
    ) raises:
        """`take`, `dual`: `HullDevPoints`'s."""
        self = Self(HullDevPoints(points, n, given, lifted, pole, take, dual), n, given, kind)
        self.there = points.lent()

    def __init__(out self, var dev: HullDevPoints, n: Int, given: Int, kind: Int) raises:
        self.there = False
        self.stay = GraphLent()
        self.aside = HullPart(0, 0, False)
        self.dev = dev^
        var ctx = self.dev.ctx.copy()
        var unread = ctx.enqueue_create_buffer[DType.int32](1)
        var found = hull_device_facets(self.dev, False, unread)
        self.at = HullAt(n, given, self.dev.pts.dim, found.count, kind, self.dev.pts.count)
        self.table = found.table.copy()
        self.i32 = ctx.enqueue_create_buffer[DType.int32](self.at.ints)
        self.step_word = self.i32.create_sub_buffer[DType.int32](self.at.word, 1)
        self.u = ctx.enqueue_create_buffer[DType.uint64](self.at.words)
        self.keys = ctx.enqueue_create_buffer[DType.uint32](self.at.room)
        self.vals = ctx.enqueue_create_buffer[DType.uint32](self.at.room)
        self.sorter = DevSorter(ctx, self.at.room)
        self.ctx = ctx^

    def places(self) -> HullAt:
        return self.at.copy()

    def run[STEP: Int](mut self, count: Int, a0: Int, a1: Int) raises:
        if count <= 0:
            return
        comptime if tab_heavy(STEP):
            if self.at.dim > HULL_FRAME_DIM:
                var each = self.dev.together(scratch_words(self.at.dim))
                for begin in range(0, count, each):  # driver-loop: over the launches the work words take
                    self._launch[STEP, False](begin, min(each, count - begin), a0, a1)
                return
        self._launch[STEP, True](0, count, a0, a1)

    def _launch[STEP: Int, HELD: Bool](mut self, begin: Int, count: Int, a0: Int, a1: Int) raises:
        self.ctx.enqueue_function[tab_kernel[STEP, HELD]](
            Int64(count), Int64(begin), Int64(a0), Int64(a1), Int32(self.at.n), Int32(self.at.given), Int32(self.at.dim),
            Int32(self.at.f), Int32(self.at.kind), Int32(self.dev.pts.pole), Int32(self.dev.pts.most + 1),
            Int32(self.dev.pts.count), Int32(len(self.dev.pts.primes)), self.table.unsafe_ptr(), self.i32.unsafe_ptr(),
            self.u.unsafe_ptr(), self.keys.unsafe_ptr(), self.vals.unsafe_ptr(), self.dev.points.unsafe_ptr(),
            self.dev.mant.unsafe_ptr(), self.dev.shift.unsafe_ptr(), self.dev.primes.unsafe_ptr(),
            self.dev.powers.unsafe_ptr(), self.dev.work.unsafe_ptr(), grid_dim=_blocks(count), block_dim=CSG_TPB)

    def sort(mut self, count: Int, bound: Int) raises:
        self.sorter.sort(self.ctx, count, self.keys, self.vals)

    def total(mut self, count: Int) raises -> Int:
        var dst = self.i32.create_sub_buffer[DType.int32](self.at.pos, count + 1)
        if count == 0:
            self.ctx.enqueue_memset(dst, Int32(0))
            self.ctx.synchronize()
            _ = dst^
            return 0
        var src = self.i32.create_sub_buffer[DType.int32](self.at.mark, count)
        var sums = _dev_scan(self.ctx, src, count)
        var given = sums.create_sub_buffer[DType.int32](0, count + 1)
        self.ctx.enqueue_copy(dst_buf=dst, src_buf=given)
        var got = _dev_word(self.ctx, sums, count)  # (waits)
        _ = src^
        _ = dst^
        _ = given^
        _ = sums^
        return got

    def clear(mut self) raises:
        self.ctx.enqueue_memset(self.step_word, Int32(0))

    def word(mut self) raises -> Bool:
        return _dev_word(self.ctx, self.step_word, 0) != 0

    def ints(mut self, at: Int, count: Int) raises -> HullField[DType.int32]:
        if self.there:
            self.stay.keep_as[DType.int32](self.ctx, self.i32, MEMBER_I32, count, at)
            return HullField[DType.int32](count=count, kept=len(self.stay.at) - 1)
        if count == 0:
            return HullField[DType.int32]()
        var view = self.i32.create_sub_buffer[DType.int32](at, count)
        var got = transfer_download_list[DType.int32](self.ctx, view, count)
        _ = view^
        return HullField[DType.int32](got^)

    def set_int(mut self, at: Int, value: Int) raises:
        var one = self.i32.create_sub_buffer[DType.int32](at, 1)
        self.ctx.enqueue_memset(one, Int32(value))
        _ = one^  # a view: the arena is the run's, and the read that follows waits

    def leave(mut self, at: Int, count: Int, word: Int) raises:
        """`ints` that stay on the device: into the slot the hand-off word names (core/fold_x_device.mojo). Waits."""
        if count > 0:
            fold_x_store_into(self.ctx, word, self.i32.create_sub_buffer[DType.float32](at, count), count)

    def numbers(mut self, at: Int, count: Int) raises -> HullField[DType.uint64]:
        if self.there:
            self.stay.keep_as[DType.uint64](self.ctx, self.u, MEMBER_F64, count, at)
            return HullField[DType.uint64](count=count, kept=len(self.stay.at) - 1)
        if count == 0:
            return HullField[DType.uint64]()
        var view = self.u.create_sub_buffer[DType.uint64](at, count)
        var got = transfer_download_list[DType.uint64](self.ctx, view, count)
        _ = view^
        return HullField[DType.uint64](got^)

    def put(mut self, at: Int, words: List[UInt64]) raises:
        var given = transfer_upload_list[DType.uint64](self.ctx, words, len(words), len(words))
        var view = self.u.create_sub_buffer[DType.uint64](at, len(words))
        self.ctx.enqueue_copy(dst_buf=view, src_buf=given)
        self.ctx.synchronize()
        _ = view^
        _ = given^
        self.aside.into(self.ctx, self.u, at)  # (nothing where the numbers were all the host's)

    def dual_points(mut self) raises -> HullField[DType.uint64]:
        """The points the device made of the halfspaces (`HullDevPoints`'s `dual`)."""
        var count = self.at.n * self.at.given
        if self.there:
            self.stay.keep_as[DType.uint64](self.ctx, self.dev.points, MEMBER_F64, count)
            return HullField[DType.uint64](count=count, kept=len(self.stay.at) - 1)
        return HullField[DType.uint64](transfer_download_list[DType.uint64](self.ctx, self.dev.points, count))

    def again(mut self) raises:
        var one = self.i32.create_sub_buffer[DType.int32](self.at.one, self.at.n)
        var found = hull_device_facets(self.dev, True, one)
        _ = one^
        self.at = HullAt(self.at.n, self.at.given, self.at.dim, found.count, self.at.kind, self.dev.pts.count)
        self.table = found.table.copy()
        self.i32 = self.ctx.enqueue_create_buffer[DType.int32](self.at.ints)
        self.step_word = self.i32.create_sub_buffer[DType.int32](self.at.word, 1)
        self.u = self.ctx.enqueue_create_buffer[DType.uint64](self.at.words)
        self.keys = self.ctx.enqueue_create_buffer[DType.uint32](self.at.room)
        self.vals = self.ctx.enqueue_create_buffer[DType.uint32](self.at.room)

    def unit(self) -> Int:
        return self.dev.pts.low - 1075


# ---------------------------------------------------------------- the three functions


# (`stay` in each: where the tables of a call lent an array on the device are left, by `HullField.kept`)


def convex_hull_of(var points: HullGiven, n: Int, d: Int, mut stay: GraphLent) raises -> HullAnswer:
    """`scipy.spatial.ConvexHull` of n points of d float64 coordinates, given as their words."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var e = _TablesHost(points.taken(), n, d, False, 1, HULL_KIND_HULL, n)
        return hull_answer(e)
    else:
        var e = _TablesDevice(points, n, d, False, 1, HULL_KIND_HULL, n, False)
        var got = hull_answer(e)
        swap(stay, e.stay)
        return got^


def delaunay_of(var points: HullGiven, n: Int, d: Int, furthest: Bool, mut stay: GraphLent) raises -> DelaunayAnswer:
    """`scipy.spatial.Delaunay`: the point at infinity above the lifted points leaves the nearest-site triangulation, below
    them the farthest."""
    var pole = -1 if furthest else 1
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var e = _TablesHost(points.taken(), n, d, True, pole, HULL_KIND_DELAUNAY, n)
        return delaunay_answer(e)
    else:
        var e = _TablesDevice(points, n, d, True, pole, HULL_KIND_DELAUNAY, n, False)
        var got = delaunay_answer(e)
        swap(stay, e.stay)
        return got^


struct DelaunayEdges(Movable):
    """The edges of `scipy.spatial.Delaunay`'s triangulation of n points of d float64 coordinates (its
    vertex_neighbor_vertices), as another run reads them: `starts` (n + 1 int32) and `items` (`count` int32, ascending in
    each point's row) are host addresses on the CPU column and hand-off words on a GPU column, where they never leave the
    device. This value owns them: its holder names it after that run."""
    var count: Int
    var starts: Int
    var items: Int
    var home_starts: List[Int32]
    var home_items: List[Int32]
    var stay: GraphLent

    def __init__(out self, coords: Int, n: Int, d: Int) raises:
        """`coords`: n x d float32, a host address, or on a GPU column the hand-off word of coordinates on the device."""
        self.home_starts = List[Int32]()
        self.home_items = List[Int32]()
        self.stay = GraphLent()
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            var single = read_f32(coords, n * d)
            var points = List[UInt64](capacity=n * d)
            for x in single:  # (the CPU column's own pass, small beside the hull)
                points.append(sf64_from_f32(x))
            var e = _TablesHost(points^, n, d, True, 1, HULL_KIND_DELAUNAY, n)
            self.count = delaunay_edges(e)
            var at = e.places()
            self.home_starts = _part(e.i32, at.iptr, n + 1)
            self.home_items = _part(e.i32, at.item, self.count)
            self.starts = Int(self.home_starts.unsafe_ptr())
            self.items = Int(self.home_items.unsafe_ptr())
        else:
            var e = _TablesDevice(HullDevPoints.of_float32(coords, n, d), n, d, HULL_KIND_DELAUNAY)
            self.count = delaunay_edges(e)
            var at = e.places()
            self.starts = self.stay.place_ids(n + 1)
            self.items = self.stay.place_ids(max(self.count, 1))
            e.leave(at.iptr, n + 1, self.starts)
            e.leave(at.item, self.count, self.items)

    def keep(self):
        """Named after the last run that reads the edges."""
        pass


def voronoi_of(var points: HullGiven, n: Int, d: Int, furthest: Bool, mut stay: GraphLent) raises -> VoronoiAnswer:
    """`scipy.spatial.Voronoi`, of the nearest site or (`furthest`) of the farthest."""
    var pole = -1 if furthest else 1
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var e = _TablesHost(points.taken(), n, d, True, pole, HULL_KIND_VORONOI, n)
        return voronoi_answer(e)
    else:
        var e = _TablesDevice(points, n, d, True, pole, HULL_KIND_VORONOI, n, False)
        var got = voronoi_answer(e)
        swap(stay, e.stay)
        return got^


# ---------------------------------------------------------------- lane w807: the sphere, the halfspaces, the search


def spherical_voronoi_of(
    var points: HullGiven, n: Int, d: Int, param: List[UInt64], center: HullPart, mut stay: GraphLent
) raises -> SphereAnswer:
    """`scipy.spatial.SphericalVoronoi` of n points of d float64 coordinates on a sphere. `param`: the center (d words),
    then x_neighbors/hull_tables.mojo's PARAM_* words (the radius, the threshold times it, its square, the radius's).
    `center`: the center where it lies on the device, in the place of `param`'s; else of no number."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var e = _TablesHost(points.taken(), n, d, False, 1, HULL_KIND_SPHERE, n)
        return sphere_answer(e, param)
    else:
        var e = _TablesDevice(points, n, d, False, 1, HULL_KIND_SPHERE, n, False)
        e.aside = center.copy()
        var got = sphere_answer(e, param)
        swap(stay, e.stay)
        return got^


def halfspace_of(
    halves: HullGiven, n: Int, d: Int, mut duals: HullField[DType.uint64], mut stay: GraphLent
) raises -> HalfspaceAnswer:
    """`scipy.spatial.HalfspaceIntersection`. `halves`: n halfspaces of d + 1 float64 words (the normal and the offset:
    normal . x + offset <= 0), then the interior point's d words (on the device: the last of its parts). The answer is read
    off the hull of the halfspaces' dual points (`dual_cell`), which are left in `duals`: a GPU column makes them on the
    device, the CPU column over its cores, by the one cell."""
    var param = List[UInt64](length=d + PARAM_WORDS, fill=UInt64(0))
    if not halves.lent():
        for c in range(d):  # small-loop(the interior point's coordinates)
            param[c] = halves.host[n * (d + 1) + c]
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var points = List[UInt64](length=n * d, fill=UInt64(0))
        var outside: List[Int32] = [Int32(0)]
        var ph = halves.host.unsafe_ptr()
        var pd = points.unsafe_ptr()
        var po = outside.unsafe_ptr()

        def one(i: Int) {imm ph, imm pd, imm po, imm d, imm n}:
            if not dual_cell(ph, i, d, n, pd):
                po[unsafe_offset=0] = Int32(1)

        host_items(one, n, 16 * n * d)
        if outside[0] != 0:  # (both lists are named here and below, after the last write through their addresses)
            raise Error(HULL_OUTSIDE_TEXT)
        duals = HullField[DType.uint64](points.copy())
        var e = _TablesHost(points^, n, d, False, 1, HULL_KIND_SPHERE, n)
        return halfspace_answer(e, param)
    else:
        var e = _TablesDevice(halves, n, d, False, 1, HULL_KIND_SPHERE, n, True)
        if halves.lent():
            e.aside = halves.parts[len(halves.parts) - 1].copy()
        duals = e.dual_points()
        var got = halfspace_answer(e, param)
        swap(stay, e.stay)
        return got^


def search_slack(d: Int) -> UInt64:
    """The bound of `orient_cell`'s float test in d dimensions, 64 d^4 d! 4^d 2^-52, as a float64 word. Host only, once a
    call."""
    var worst = 1.4210854715202004e-14 * Float64(d * d * d * d)  # 64 d^4 2^-52
    for k in range(1, d + 1):
        worst *= 4.0 * Float64(k)
    return bitcast[DType.uint64](worst)


def tsearch_of(var points: List[UInt64], n: Int, asked: Int, d: Int) raises -> List[Int32]:
    """`scipy.spatial.tsearch`. `points`: the n points of the triangulation and then the `asked` points to find, d float64
    words each. The triangulation is `delaunay_of`'s of the first n (the same fixed order, so the same simplices in the
    same rows); the others are prepared with them, so that every test of one against a simplex is exact, and take no
    part in it."""
    var slack = search_slack(d)
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var e = _TablesHost(points^, n + asked, d, True, 1, HULL_KIND_SEARCH, n)
        search_answer(e, n, slack)
        var found = e.ints(e.at.one + n, asked)
        return found.taken()
    else:
        var e = _TablesDevice(HullGiven(points^), n + asked, d, True, 1, HULL_KIND_SEARCH, n, False)
        search_answer(e, n, slack)
        var found = e.ints(e.at.one + n, asked)
        return found.taken()


def tsearch_lent(points: HullGiven, n: Int, asked: Int, d: Int, mut stay: GraphLent) raises:
    """`tsearch_of` of arrays on the device: its answer, `asked` >= 1 int32, is the next one of `stay`. A point to find that
    is not finite, which the host's caller takes out of its list, is taken out there: -1."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
    else:
        var ctx = _dev_ctx()
        var made = points.on(ctx)
        var unfit = ctx.enqueue_create_buffer[DType.int32](asked)
        ctx.enqueue_function[hull_unfit_kernel](
            Int32(asked), Int32(n), Int32(d), made.unsafe_ptr(), unfit.unsafe_ptr(), grid_dim=_blocks(asked),
            block_dim=CSG_TPB)
        var e = _TablesDevice(HullDevPoints(ctx.copy(), made^, n + asked, d, True, 1, n), n + asked, d, HULL_KIND_SEARCH)
        search_answer(e, n, search_slack(d))
        var found = e.i32.create_sub_buffer[DType.int32](e.at.one + n, asked)
        ctx.enqueue_function[hull_unfound_kernel](
            Int32(asked), unfit.unsafe_ptr(), found.unsafe_ptr(), grid_dim=_blocks(asked), block_dim=CSG_TPB)
        stay.keep_ids(ctx, found, asked)  # (waits)
        _ = unfit^  # written and read by the launches above
        _ = found^
        _ = e^
