# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CONVEX HULL IN ANY DIMENSION, WITH EXACT SIGNS (lane w780, 2026-12-23): scipy.spatial `ConvexHull`, `Delaunay` and
`Voronoi`.

WHY BESIDE x_neighbors/spatial_par.mojo. That body answers another question: the EDGES of the Delaunay subdivision of
points in the plane or in space (`spatial_neighbors`), where the chords of cocircular points are no edges. Here the
answer is simplices with their neighbours, hyperplanes and volumes, in any dimension of two or more, a cocircular
polygon triangulated as Qhull triangulates it.

ONE HULL. The points are inserted one at a time in a fixed shuffled order (the randomized incremental hull with
Quickhull's outside sets, Barber, Dobkin and Huhdanpaa 1996): a point outside some facet takes the place of every facet it
sees, a new facet standing on each ridge between a seen and an unseen one. The Delaunay triangulation is the lower hull
of the points lifted to the paraboloid sum x_j^2, made with one added point at infinity above it: the facets without that
point are the simplices, those with it the convex hull's facets.

THE SIGNS ARE EXACT. Whether a point lies outside a facet is the sign of a determinant of differences of coordinates.
Float64 gives it when it is larger than the most its rounding can be (`_side`); else the coordinates, which are whole
numbers times one power of two, are taken modulo enough primes near 2^31 to hold any such determinant, and the sign is
read from its mixed-radix digits (`_exact_sign`): no rounding at all. So the facets do not depend on the machine, and a
point on a facet's plane is no more outside it than one below: the hull of a grid has the grid's corners alone.

SERIAL BY NATURE: each insertion works on the hull the insertions before it left. It runs on the CPU of every library,
and a GPU library's entry says so (core/host_ran.mojo). The numbers of the answer (normals, volumes, circumcenters) are
float64 with every product rounded by itself (`identical_mul64`), so every CPU gives the same bits. No state."""
from std.math import sqrt
from std.memory import bitcast
from checks.numerics import identical_mul64
from cluster.impl.detail.host_rng import HostRng

comptime HULL_NONE = Int32(-1)
comptime HULL_FEW_TEXT = "RuntimeError: QH6214 qhull input error: not enough points to construct initial simplex (the points span fewer dimensions than they have)"


@always_inline
def _mulmod(a: UInt64, b: UInt64, p: UInt64) -> UInt64:
    return (a * b) % p


def _powmod(a: UInt64, e_in: UInt64, p: UInt64) -> UInt64:
    var r = UInt64(1)
    var b = a % p
    var e = e_in
    while e > 0:
        if e & 1 != 0:
            r = _mulmod(r, b, p)
        b = _mulmod(b, b, p)
        e >>= 1
    return r


def _is_prime(p: Int) -> Bool:
    """Trial division (p odd, below 2^31)."""
    var q = 3
    while q * q <= p:
        if p % q == 0:
            return False
        q += 2
    return True


def _factorial_bits(n: Int) -> Int:
    """An upper bound of log2(n!)."""
    var bits = 0
    for k in range(2, n + 1):
        var b = 0
        while (1 << b) < k:
            b += 1
        bits += b
    return bits


struct HullPoints(Movable):
    """The points in the hull's space (`dim` coordinates: the given ones and, `lifted`, their square sum): in float64
    about the first point, and exactly, each given coordinate mant * 2^shift of one unit. Point number `n` is the point
    at infinity of a lifted set."""
    var n: Int
    var given: Int
    var dim: Int
    var lifted: Bool
    var near: List[Float64]
    var mant: List[Int64]
    var shift: List[Int32]
    var primes: List[UInt64]
    var powers: List[UInt64]  # 2^s modulo each prime, s = 0 .. most
    var most: Int
    var turns: List[UInt64]  # the inverse of prime j modulo prime i, at [i * count + j]

    def __init__(out self, points: List[Float64], n: Int, given: Int, lifted: Bool):
        self.n = n
        self.given = given
        self.dim = given + (1 if lifted else 0)
        self.lifted = lifted
        self.near = List[Float64](capacity=n * self.dim)
        self.mant = List[Int64](capacity=n * given)
        self.shift = List[Int32](capacity=n * given)
        self.primes = List[UInt64]()
        self.powers = List[UInt64]()
        self.turns = List[UInt64]()
        var lowest = 1 << 20
        var bits = 1  # the most bits of a coordinate in the unit 2^lowest
        var top = -(1 << 20)
        for i in range(n):
            var square = 0.0
            for j in range(given):
                var v = points[i * given + j]
                var c = v - points[j]
                self.near.append(c)
                square += identical_mul64(c, c)
                var word = bitcast[DType.uint64](v)
                var m = Int64(word & UInt64(0xFFFFFFFFFFFFF))
                var e = Int((word >> 52) & UInt64(0x7FF))
                if e == 0:
                    e = 1
                else:
                    m |= Int64(1) << 52
                if m == 0:
                    e = 0
                else:
                    while m & 1 == 0:
                        m >>= 1
                        e += 1
                    lowest = min(lowest, e)
                    var width = 0
                    while (m >> Int64(width)) != 0:
                        width += 1
                    top = max(top, e + width)
                self.mant.append(-m if (word >> 63) != 0 else m)
                self.shift.append(Int32(e))
            if lifted:
                self.near.append(square)
        self.most = 0
        for t in range(n * given):
            if self.mant[t] != 0:
                self.shift[t] -= Int32(lowest)
                self.most = max(self.most, Int(self.shift[t]))
        bits = max(1, top - lowest) + 1  # a difference of two
        var total = given * bits + _factorial_bits(self.dim) + 2
        if lifted:
            total += 2 * bits + _factorial_bits(given) + 2
        var count = total // 30 + 1
        var p = 2147483647
        while len(self.primes) < count:  # the primes below 2^31, downward (each above 2^30)
            if _is_prime(p):
                self.primes.append(UInt64(p))
            p -= 2
        for i in range(count):
            var q = self.primes[i]
            var w = UInt64(1)
            for _ in range(self.most + 1):
                self.powers.append(w)
                w = (w + w) % q
            for j in range(count):
                self.turns.append(_powmod(self.primes[j], q - 2, q) if j < i else UInt64(0))

    def _word(self, point: Int, axis: Int, which: Int) -> UInt64:
        """A given coordinate modulo prime `which`."""
        var q = self.primes[which]
        var t = point * self.given + axis
        var m = self.mant[t]
        var r = _mulmod(UInt64(m if m >= 0 else -m) % q, self.powers[which * (self.most + 1) + Int(self.shift[t])], q)
        return r if m >= 0 or r == 0 else q - r

    def _exact_sign(self, ids: List[Int32], dim: Int) -> Int:
        """The sign of the dim x dim determinant whose rows are ids[r] - ids[0], r = 1 .. dim (the infinite point: the
        direction of the last axis), in the first `dim` coordinates; ids[0] is finite."""
        var count = len(self.primes)
        var digits = List[Int64](capacity=count)  # symmetric mixed-radix digits, the last nonzero one has the sign
        var sign = 0
        var a = List[UInt64](length=dim * dim, fill=UInt64(0))
        var base = List[UInt64](length=dim, fill=UInt64(0))
        for which in range(count):
            var q = self.primes[which]
            for r in range(dim + 1):
                if Int(ids[r]) == self.n:
                    for c in range(dim):
                        a[(r - 1) * dim + c] = UInt64(1) if c == dim - 1 else UInt64(0)
                    continue
                var square = UInt64(0)
                for c in range(self.given):
                    var w = self._word(Int(ids[r]), c, which)
                    square = (square + _mulmod(w, w, q)) % q
                    if c >= dim:
                        continue
                    if r == 0:
                        base[c] = w
                    else:
                        a[(r - 1) * dim + c] = (w + q - base[c]) % q
                if dim > self.given:
                    if r == 0:
                        base[dim - 1] = square
                    else:
                        a[(r - 1) * dim + dim - 1] = (square + q - base[dim - 1]) % q
            # the determinant modulo q by elimination
            var det = UInt64(1)
            for k in range(dim):
                var pivot = k
                while pivot < dim and a[pivot * dim + k] == 0:
                    pivot += 1
                if pivot == dim:
                    det = UInt64(0)
                    break
                if pivot != k:
                    for c in range(k, dim):
                        var swapped = a[k * dim + c]
                        a[k * dim + c] = a[pivot * dim + c]
                        a[pivot * dim + c] = swapped
                    det = (q - det) % q
                det = _mulmod(det, a[k * dim + k], q)
                var turn = _powmod(a[k * dim + k], q - 2, q)
                for r in range(k + 1, dim):
                    var scale = _mulmod(a[r * dim + k], turn, q)
                    if scale != 0:
                        for c in range(k + 1, dim):
                            a[r * dim + c] = (a[r * dim + c] + q - _mulmod(scale, a[k * dim + c], q)) % q
            # its next digit
            var t = det
            for j in range(which):
                var d = digits[j] % Int64(q)
                var low = UInt64(d if d >= 0 else d + Int64(q))
                t = _mulmod((t + q - low) % q, self.turns[which * count + j], q)
            var digit = Int64(t) if t <= q // 2 else Int64(t) - Int64(q)
            digits.append(digit)
            if digit != 0:
                sign = 1 if digit > 0 else -1
        return sign

    def spans(self, chosen: List[Int32], candidate: Int) -> Bool:
        """The candidate leaves the flat through the chosen points, in the given coordinates (exact: a rank modulo any
        prime is at most the true one, and the primes together hold every minor)."""
        var rows = len(chosen)
        var a = List[UInt64](length=rows * self.given, fill=UInt64(0))
        for which in range(len(self.primes)):
            var q = self.primes[which]
            for r in range(rows):
                var point = candidate if r == rows - 1 else Int(chosen[r + 1])
                for c in range(self.given):
                    a[r * self.given + c] = (self._word(point, c, which) + q - self._word(Int(chosen[0]), c, which)) % q
            var rank = 0
            for c in range(self.given):
                var pivot = rank
                while pivot < rows and a[pivot * self.given + c] == 0:
                    pivot += 1
                if pivot == rows:
                    continue
                for t in range(self.given):
                    var swapped = a[rank * self.given + t]
                    a[rank * self.given + t] = a[pivot * self.given + t]
                    a[pivot * self.given + t] = swapped
                var turn = _powmod(a[rank * self.given + c], q - 2, q)
                for r in range(rank + 1, rows):
                    var scale = _mulmod(a[r * self.given + c], turn, q)
                    for t in range(self.given):
                        a[r * self.given + t] = (a[r * self.given + t] + q
                                                 - _mulmod(scale, a[rank * self.given + t], q)) % q
                rank += 1
                if rank == rows:
                    return True
        return False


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


struct Hull(Movable):
    """The facets: `dim` point numbers each, the facet across the ridge opposite each, the float64 normal (outward), and
    whether the facet still stands."""
    var pts: HullPoints
    var dim: Int
    var vert: List[Int32]
    var nbr: List[Int32]
    var normal: List[Float64]
    var slack: List[Float64]  # what a facet's test can be wrong by, per unit of the point's size
    var foot: List[Int32]  # the finite point a facet's test starts from
    var turn: List[Int]  # 1 or -1: the sign of the determinant outside
    var stands: List[Bool]
    var first: List[Int32]  # the starting simplex

    def __init__(out self, var pts: HullPoints, skipped: List[Bool]) raises:
        """The whole hull (module note) of the points not `skipped` (empty: of all)."""
        self.dim = pts.dim
        self.pts = pts^
        self.vert = List[Int32]()
        self.nbr = List[Int32]()
        self.normal = List[Float64]()
        self.slack = List[Float64]()
        self.foot = List[Int32]()
        self.turn = List[Int]()
        self.stands = List[Bool]()
        self.first = List[Int32]()
        var n = self.pts.n
        var dim = self.dim
        # the fixed shuffled order
        var rng = HostRng(UInt64(0))
        var order = List[Int32](capacity=n)
        for i in range(n):
            if len(skipped) == 0 or not skipped[i]:
                order.append(Int32(i))
        var used = len(order)
        for i in range(used - 1, 0, -1):
            var j = rng.next_index(i + 1)
            var swapped = order[i]
            order[i] = order[j]
            order[j] = swapped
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
                if self._side(f, p) > 0:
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
                    if self._side(g, p) > 0:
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
                            if self._side(g, Int(w)) > 0:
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
        """The plane of the last facet written, and which side of it is outside: the starting simplex is inside."""
        var dim = self.dim
        var f = len(self.stands)
        var foot = self.vert[f * dim]
        if Int(foot) == self.pts.n:
            foot = self.vert[f * dim + 1]
        self.foot.append(foot)
        var rows = List[Float64](capacity=(dim - 1) * dim)
        var size = 1.0
        for t in range(dim):
            var w = self.vert[f * dim + t]
            if w == foot:
                continue
            var reach = 0.0
            for c in range(dim):
                if Int(w) == self.pts.n:
                    rows.append(1.0 if c == dim - 1 else 0.0)
                    reach = 1.0
                else:
                    var a = self.pts.near[Int(w) * dim + c]
                    var b = self.pts.near[Int(foot) * dim + c]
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
            self.normal.append(d if (dim - 1 + c) % 2 == 0 else -d)
        # elimination of a matrix of order dim errs by less than 64 dim^3 4^dim rounding units of the rows' sizes
        var worst = 1.4210854715202004e-14 * Float64(dim * dim * dim)
        for _ in range(dim):
            worst *= 4.0
        self.slack.append(identical_mul64(worst, size))
        self.stands.append(True)
        self.turn.append(1)
        for k in range(len(self.first)):
            var s = self._side(f, Int(self.first[k]))
            if s != 0:
                if s > 0:
                    self.turn[f] = -1
                    for c in range(dim):
                        self.normal[f * dim + c] = -self.normal[f * dim + c]
                break

    def _row_sign(self, f: Int, p: Int) -> Int:
        """`_side`'s exact answer."""
        var ids = List[Int32](capacity=self.dim + 1)
        ids.append(self.foot[f])
        for t in range(self.dim):
            var w = self.vert[f * self.dim + t]
            if w != self.foot[f]:
                ids.append(w)
        ids.append(Int32(p))
        return self.pts._exact_sign(ids, self.dim) * self.turn[f]

    def _side(self, f: Int, p: Int) -> Int:
        """1 when point p is outside facet f, 0 on its plane, -1 inside."""
        var dim = self.dim
        for t in range(dim):
            if Int(self.vert[f * dim + t]) == p:
                return 0
        var foot = Int(self.foot[f])
        var value = 0.0
        var reach = 0.0
        if p == self.pts.n:
            value = self.normal[f * dim + dim - 1]
            reach = 1.0
        else:
            for c in range(dim):
                var a = self.pts.near[p * dim + c]
                var b = self.pts.near[foot * dim + c]
                value += identical_mul64(self.normal[f * dim + c], a - b)
                reach += abs(a) + abs(b)
        var room = identical_mul64(self.slack[f], reach)
        # (a NaN, an overflow or an underflow of the bound falls through to the exact sign)
        if room > 1e-280 and room < 1e280:
            if value > room:
                return 1
            if value < -room:
                return -1
        return self._row_sign(f, p)


# ---------------------------------------------------------------- the answers


def convex_hull_of(points: List[Float64], n: Int, d: Int) raises -> Hull:
    """The hull of the points with its corners alone as vertices. A point inside an edge or a face can become a vertex
    when it is inserted before the corners around it; it is then found by the planes of its facets, of which a corner
    has at least d different ones (in the plane and in space exactly the corners have), and the hull is made again
    without those points."""
    var hull = Hull(HullPoints(points, n, d, False), List[Bool]())
    var skipped = List[Bool](length=n, fill=True)
    var again = False
    var facets = List[List[Int]]()  # the standing facets of each vertex
    for _ in range(n):
        facets.append(List[Int]())
    for f in range(len(hull.stands)):
        if hull.stands[f]:
            for t in range(d):
                facets[Int(hull.vert[f * d + t])].append(f)
    for p in range(n):
        if len(facets[p]) == 0:
            continue
        var planes = List[Int]()
        for k in range(len(facets[p])):
            var f = facets[p][k]
            var known = False
            for r in range(len(planes)):
                var same = True
                for t in range(d):
                    if hull._side(planes[r], Int(hull.vert[f * d + t])) != 0:
                        same = False
                        break
                if same:
                    known = True
                    break
            if not known:
                planes.append(f)
                if len(planes) == d:
                    break
        if len(planes) == d:
            skipped[p] = False
        else:
            again = True
    if again:
        hull = Hull(HullPoints(points, n, d, False), skipped)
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
                var f = rows.facet[i]
                var dx = hull.pts.near[other * 2] - hull.pts.near[start * 2]
                var dy = hull.pts.near[other * 2 + 1] - hull.pts.near[start * 2 + 1]
                # the outward normal turned a quarter to the left is the way counterclockwise
                if identical_mul64(-hull.normal[2 * f + 1], dx) + identical_mul64(hull.normal[2 * f], dy) > 0.0:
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
            var f = rows.facet[i]
            var square = 0.0
            for c in range(dim):
                square += identical_mul64(hull.normal[f * dim + c], hull.normal[f * dim + c])
            var length = sqrt(square)
            var offset = 0.0
            var height = 0.0  # the facet's plane above the first point, times `length`
            var foot = Int(hull.foot[f])
            for c in range(dim):
                var unit = hull.normal[f * dim + c] / length
                self.equations.append(unit)
                offset -= identical_mul64(unit, points[foot * dim + c])
                height += identical_mul64(hull.normal[f * dim + c], hull.pts.near[foot * dim + c])
            self.equations.append(offset)
            self.area += length / under
            self.volume += height / (under * Float64(dim))


def orient_plane_rows(hull: Hull, mut rows: Simplices):
    """The triangles of a plane triangulation counterclockwise, as SciPy gives them: the last two points of a clockwise
    row (and what lies across from them) change places. The sign is exact."""
    for i in range(rows.count):
        var ids: List[Int32] = [rows.vert[3 * i], rows.vert[3 * i + 1], rows.vert[3 * i + 2]]
        if hull.pts._exact_sign(ids, 2) < 0:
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


def _flat_outside(hull: Hull, rows: Simplices, ring: List[Int], p: Int32, q: Int32) -> Bool:
    """The two facets of the points' hull at an outer edge p q of space lie in one plane. `ring`: the simplices around the
    edge, from one of the two to the other."""
    var dim = hull.dim
    var outer = List[Int]()  # the two facets with the point at infinity
    for side in range(2):
        var i = ring[0] if side == 0 else ring[len(ring) - 1]
        for c in range(rows.width):
            var w = rows.vert[i * rows.width + c]
            if w == p or w == q or rows.nbr[i * rows.width + c] >= 0:
                continue
            for t in range(dim):
                if hull.vert[rows.facet[i] * dim + t] == w:
                    var g = Int(hull.nbr[rows.facet[i] * dim + t])
                    if len(outer) == 0 or outer[0] != g:
                        outer.append(g)
    if len(outer) < 2:
        return False
    for t in range(dim):
        var w = Int(hull.vert[outer[1] * dim + t])
        if hull._side(outer[0], w) != 0:
            return False
    return True


def voronoi_of(hull: Hull, points: List[Float64], n: Int, d: Int, rows: Simplices, holds: PointLists) -> VoronoiAnswer:
    """The diagram of the triangulation `rows`: a vertex a set of simplices on one sphere (joined where a simplex's
    opposite point lies on its neighbour's sphere, by the hull's exact signs), numbered by its lowest simplex; a ridge a
    pair of points that is an edge of the subdivision (a chord of cospherical points is none; in four or more dimensions
    by the count of the planes around it), the pairs in lexicographic order; a region a
    point's vertices. In the plane a region's vertices, and in space a ridge's, stand in their order around it; else
    ascending; -1 first."""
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
            if hull._side(rows.facet[i], Int(far)) == 0:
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
            # a chord of points on one sphere is no edge of the subdivision, so no ridge: the hull's planes around an
            # edge of it are at least d (in the plane two, in space three; a plane at infinity counts)
            var planes = len(list)
            if open and d >= 3:
                planes += 0 if d == 3 and _flat_outside(hull, rows, both, Int32(p), q) else 1
            if planes < d:
                continue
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
