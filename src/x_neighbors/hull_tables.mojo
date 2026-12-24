# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT scipy.spatial ANSWERS OF A HULL'S FACETS (lane w780's answers, as one body for both columns lane w781, 2026-12-23):
`ConvexHull`'s, `Delaunay`'s and `Voronoi`'s tables and numbers.

An answer is a row of STEPS over the facets, the simplices, the points or the pairs of points, with stable sorts and
running sums between them. `tab_item[STEP]` is an item of a step; the CPU column runs the items over its cores, a GPU column
one thread per item (`tab_kernel`), and one driver per answer (`hull_answer`, `delaunay_answer`, `voronoi_answer`) issues
the steps on whichever `HullExec` it is given. An item writes its own words and reads what earlier steps left, so both
columns return the same tables. The volume is taken from the whole numbers (`volume_cell`). The other float64 numbers
(hyperplanes, area, circumcenters) are computed on their
words by core/d64_words.mojo's operations, correctly rounded one by one on every processor (no float64 value in a kernel:
lane w794), in one fixed order that does not depend on the order the hull was found in (`_face` and `_center` take a
facet's points ascending): a sum over the facets is made of `SUM_BLOCK` rows at a time, then of the blocks. What each
number is and how exact: x_neighbors/hull_points.mojo's note.

THE FACETS come as one table of int32 words: `dim` corners each, the facet across from each corner, and the sign (1 or -1)
that the determinant of the facet's other corners and a point, each less its first finite corner, has outside.

THE ORDER OF THE ANSWER. A simplex's points ascend and the rows are in lexicographic order; plane triangles then run
counterclockwise, as SciPy gives them. No state."""
from std.atomic import Atomic
from core.d64_words import D64_ONE, D64_ZERO, dabs, dadd, dcanon0, ddiv, dfrom_int, dmul, dneg, dsqrt, dsub
from x_neighbors.hull_points import (
    facet_det_cell, mod_mul, mod_pow, normal_cell, on_plane_cell, pow2_word, rank_cell, scale2_cell, unit_shift,
)

comptime HULL_KIND_HULL = 0
comptime HULL_KIND_DELAUNAY = 1
comptime HULL_KIND_VORONOI = 2
comptime SUM_BLOCK = 1024

comptime TAB_PICK = 0  # a facet: whether it is wanted (a0: the ones with the point at infinity)
comptime TAB_ROW = 1  # a wanted facet: its row, points ascending (a0: the row's width)
comptime TAB_ROW_KEY = 2  # a row: its word a1 to sort by
comptime TAB_ROW_PUT = 3  # a row in its place; a1: the outer rows' table
comptime TAB_CROSS = 4  # a row: the rows across
comptime TAB_HOLD_KEY = 5  # an entry of the rows: its point
comptime TAB_HOLD = 6  # an entry in the points' order: its row
comptime TAB_PTR = 7  # a point: where its entries begin (a0 entries; a1: count the marked ones)
comptime TAB_ONE = 8  # a point: its lowest simplex
comptime TAB_PAIR_KEY = 9  # two points of a row in either order (a1: the word to sort by)
comptime TAB_PAIR_NEW = 10  # whether a sorted pair is another one than before it
comptime TAB_PAIR_PUT = 11
comptime TAB_ORIENT = 12  # a triangle: counterclockwise
comptime TAB_CORNER = 13  # a point: whether it is a corner of the hull (its facets' normals span the space)
comptime TAB_USED = 14
comptime TAB_USED_PUT = 15
comptime TAB_NEXT = 16  # an edge of a plane hull: the corner after its first one, counterclockwise
comptime TAB_JUMP = 17  # a corner: twice as far on
comptime TAB_PLACE = 18
comptime TAB_FACE = 19  # a facet: its hyperplane, its area and volume
comptime TAB_SUM_PART = 20
comptime TAB_SUM = 21
comptime TAB_GROUP = 22  # a simplex: a set of its own, no links (a0: the width)
comptime TAB_LINK = 23  # a simplex: which neighbours are on its sphere
comptime TAB_JOIN = 24
comptime TAB_FOLLOW = 25
comptime TAB_ROOT = 26
comptime TAB_VERTEX = 27  # a simplex: the Voronoi vertex it stands for
comptime TAB_CENTER = 28  # a set's lowest simplex: its circumcenter
comptime TAB_EDGE_KEY = 29  # two points of a row, ascending (a1: the word to sort by)
comptime TAB_EDGE_NEW = 30
comptime TAB_EDGE_PUT = 31
comptime TAB_EDGE_LIVE = 32  # an edge: whether it has a ridge, and whether that reaches infinity
comptime TAB_POINT_LIVE = 33  # a point: whether its region reaches infinity
comptime TAB_RING = 34  # a list of simplices around a point of the plane or an edge of space: in their order around it
comptime TAB_LIST_KEY = 35  # a list's entry: the word to sort by (a1: its Voronoi vertex, then its list)
comptime TAB_LIST_PUT = 36
comptime TAB_LIST_HEAD = 37  # a list: whether -1 comes before it
comptime TAB_LIST_NEW = 38  # an entry: whether it is another vertex than the ones before it
comptime TAB_HEAD_PUT = 39
comptime TAB_ITEM_PUT = 40
comptime TAB_LIVE_MARK = 41
comptime TAB_LIVE_PUT = 42
comptime TAB_VOL_PART = 43  # a block of facets and a prime: dim! times the size of their cones from a corner, modulo it
comptime TAB_VOL_FOLD = 44  # a prime: the blocks
comptime TAB_VOL = 45  # the volume from its residues (a1: the power of two of a unit of the whole numbers)


@always_inline
def _row_words[o: MutOrigin, //](a: MutPointer[UInt64, o], dim: Int) -> MutPointer[UInt64, MutUntrackedOrigin]:
    """The row words of a thread's scratch `a` (after its (dim - 1) x dim words), in the untracked form: a cell takes
    them beside `a` itself, and the two parts do not overlap."""
    return a.unsafe_offset((dim - 1) * dim).unsafe_origin_cast[MutUntrackedOrigin]()


@always_inline
def _held_words[o: MutOrigin, //](a: MutPointer[UInt64, o], dim: Int) -> MutPointer[UInt64, MutUntrackedOrigin]:
    """The held directions of the same scratch (after the row's 2 dim words), in the untracked form."""
    return a.unsafe_offset((dim + 1) * dim).unsafe_origin_cast[MutUntrackedOrigin]()


@always_inline
def tab_heavy(step: Int) -> Bool:
    """The steps that need scratch words (`scratch_words`)."""
    return (step == TAB_CORNER or step == TAB_FACE or step == TAB_LINK or step == TAB_CENTER or step == TAB_EDGE_LIVE
            or step == TAB_VOL_PART)


@always_inline
def scratch_words(dim: Int) -> Int:
    """The scratch words of an item in `dim` dimensions: the most are a rank's, the facet's edges ((dim - 1) x dim), its
    normal (2 dim) and the directions found (dim x dim + dim)."""
    return 2 * dim * dim + 2 * dim


struct HullAt(Copyable, Movable):
    """The sizes (n points of `given` coordinates, a hull in `dim` dimensions with `f` facets, `primes` primes that hold a
    determinant) and where each table stands in the int32 arena and the arena of 64-bit words."""
    var n: Int
    var given: Int
    var dim: Int
    var f: Int
    var kind: Int
    var primes: Int
    var room: Int  # the most items of a sort or a running sum
    # int32
    var row: Int
    var across: Int
    var from_facet: Int
    var vert: Int
    var nbr: Int
    var facet: Int
    var number: Int
    var other: Int  # the outer rows (Delaunay), the hull's corners (ConvexHull)
    var ptr: Int
    var hold: Int
    var own: Int  # the list an entry is in
    var mark: Int
    var pos: Int
    var one: Int
    var item: Int
    var iptr: Int
    var hop: Int
    var group: Int
    var link: Int
    var vertex: Int
    var start: Int
    var entry: Int
    var ring: Int
    var live: Int
    var open: Int
    var begin: Int  # where a list begins among the items
    var pair: Int
    var pairs: Int  # the ridges' pairs of points
    var word: Int
    var ints: Int
    # 64-bit words
    var face: Int
    var area: Int
    var area_part: Int
    var volume_part: Int  # one word: the volume
    var volume_res: Int  # a residue of the volume for each block of facets and prime
    var center: Int
    var words: Int

    @always_inline
    def __init__(out self, n: Int, given: Int, dim: Int, f: Int, kind: Int, primes: Int):
        self.n = n
        self.given = given
        self.dim = dim
        self.f = f
        self.kind = kind
        self.primes = primes
        var cells = f * dim
        var edges = cells * (dim - 1) // 2 if kind == HULL_KIND_VORONOI else 0
        var lists = max(n, edges)
        self.room = cells + n
        if kind == HULL_KIND_DELAUNAY:
            self.room = max(self.room, cells * (dim - 1))
        elif kind == HULL_KIND_VORONOI:
            self.room = max(self.room, 2 * edges)
        var on_hull = 1 if kind == HULL_KIND_HULL else 0
        var on_cells = 1 if kind == HULL_KIND_VORONOI else 0
        self.row = 0
        self.across = cells
        self.from_facet = 2 * cells
        self.vert = self.from_facet + f
        self.nbr = self.vert + cells
        self.facet = self.nbr + cells
        self.number = self.facet + f
        self.other = self.number + f
        self.ptr = self.other + max(cells, n)
        self.hold = self.ptr + n + 1
        self.own = self.hold + cells
        self.mark = self.own + max(cells, edges)
        self.pos = self.mark + self.room
        self.one = self.pos + self.room + 1
        self.item = self.one + n
        self.iptr = self.item + self.room
        self.hop = self.iptr + lists + 1
        self.group = self.hop + 4 * n * on_hull
        self.link = self.group + f * on_cells
        self.vertex = self.link + cells * on_cells
        self.start = self.vertex + f * on_cells
        self.entry = self.start + edges + 1
        self.ring = self.entry + edges
        self.live = self.ring + max(cells, edges) * on_cells
        self.open = self.live + lists * on_cells
        self.begin = self.open + lists * on_cells
        self.pair = self.begin + lists * on_cells
        self.pairs = self.pair + 2 * edges
        self.word = self.pairs + 2 * edges
        self.ints = self.word + 1
        var blocks = (f + SUM_BLOCK - 1) // SUM_BLOCK
        self.face = 0
        self.area = f * (dim + 1) * on_hull
        self.area_part = self.area + f * on_hull
        self.volume_part = self.area_part + blocks + 1
        self.volume_res = self.volume_part + 1
        self.center = self.volume_res + (blocks + 1) * primes * on_hull
        self.words = self.center + f * given * on_cells


# ---------------------------------------------------------------- what the steps share


@always_inline
def _place_of[oi: Origin, //](i32: Pointer[Int32, oi], vert: Int, width: Int, row: Int, point: Int32) -> Int:
    """The column of a point in a row (-1: not there)."""
    for c in range(width):
        if i32[vert + row * width + c] == point:
            return c
    return -1


@always_inline
def _below[ok: Origin, //](keys: Pointer[UInt32, ok], count: Int, value: UInt32) -> Int:
    """How many of the `count` ascending words are below `value`."""
    var low = 0
    var high = count
    while low < high:
        var middle = (low + high) // 2
        if keys[middle] < value:
            low = middle + 1
        else:
            high = middle
    return low


@always_inline
def _pair_columns(t: Int, width: Int, mut a: Int, mut b: Int) -> Int:
    """Pair t of the rows' points in either order: its row, and the columns of its first and its second point."""
    var per = width * (width - 1)
    var row = t // per
    var rest = t - row * per
    a = rest // (width - 1)
    b = rest - a * (width - 1)
    if b >= a:
        b += 1
    return row


@always_inline
def _edge_columns(t: Int, width: Int, mut a: Int, mut b: Int) -> Int:
    """Pair t of the rows' points, the lower first."""
    var per = width * (width - 1) // 2
    var row = t // per
    var rest = t - row * per
    a = 0
    while rest >= width - 1 - a:
        rest -= width - 1 - a
        a += 1
    b = a + 1 + rest
    return row


@always_inline
def _walk[oi: MutOrigin, //, WRITE: Bool](
    at: HullAt, i32: MutPointer[Int32, oi], first: Int, p: Int32, q: Int32, leave_in: Int32, to: Int, limit: Int,
    mut last: Int,
) -> Bool:
    """The simplices around a point p of the plane (q: -1) or an edge p q of space, in the order one passes from each to the
    next through a side that holds it, from `first` away from the point `leave_in`; whether they close a ring (else they
    end at the hull, in `last`). WRITE: their Voronoi vertices at ring[to ..]."""
    var width = at.dim
    var cur = first
    var leave = leave_in  # the point whose opposite side is passed next
    for k in range(limit):
        comptime if WRITE:
            i32[at.ring + to + k] = i32[at.vertex + cur]
        last = cur
        var following = Int(i32[at.nbr + cur * width + _place_of(i32, at.vert, width, cur, leave)])
        if following < 0:
            return False
        if following == first:
            return True
        # the point of the present simplex that is neither held nor left is left next
        var next_leave = leave
        for c in range(width):
            var w = i32[at.vert + cur * width + c]
            if w != p and w != q and w != leave:
                next_leave = w
        cur = following
        leave = next_leave
    return True


@always_inline
def det_cell[oa: MutOrigin, //](a: MutPointer[UInt64, oa], n: Int) -> UInt64:
    """The determinant of the n x n float64 words in `a` (overwritten), by elimination with row pivots (the first
    largest): the float64 operations of core/d64_words.mojo in this order, so the same word on every column. It is right to
    rounding against the largest row of `a`: a caller that needs more of rows of unlike sizes brings each to one size by a
    power of two first (`_face`; `facet_plane` of x_neighbors/hull.mojo)."""
    var det = D64_ONE
    for k in range(n):
        var pivot = k
        for r in range(k + 1, n):
            if dabs(a[r * n + k]) > dabs(a[pivot * n + k]):  # (as whole numbers the words without their signs order as the sizes do)
                pivot = r
        if dabs(a[pivot * n + k]) == 0:
            return D64_ZERO
        if pivot != k:
            for c in range(n):
                var swapped = a[k * n + c]
                a[k * n + c] = a[pivot * n + c]
                a[pivot * n + c] = swapped
            det = dneg(det)
        det = dmul(det, a[k * n + k])
        for r in range(k + 1, n):
            var scale = ddiv(a[r * n + k], a[k * n + k])
            for c in range(k + 1, n):
                a[r * n + c] = dsub(a[r * n + c], dmul(scale, a[k * n + c]))
    return det


@always_inline
def _face[oh: Origin, oi: Origin, ou: MutOrigin, ox: Origin, oa: MutOrigin, //](
    t: Int, f: Int, at: HullAt, h: Pointer[Int32, oh], i32: Pointer[Int32, oi], u: MutPointer[UInt64, ou],
    points: Pointer[UInt64, ox], a: MutPointer[UInt64, oa],
):
    """Row t of ConvexHull's hyperplanes (the unit outward normal of facet f and its offset) and the facet's area. The
    normal is the cofactors of the facet's edges, each a determinant (`det_cell`). (The volume is not a sum of float64
    cones any more: `volume_cell`.)

    THE ORDER (lane w794). The edges run from the facet's FOOT to its others, ascending (row t of the simplices), not in
    the order the hull happened to find the corners in: the numbers are then the same however the hull was found,
    and a test can state them. The foot is the corner whose largest coordinate is the least in size, the lowest such
    point (lane w812): a difference then drops no more than the last digits of its own point's coordinates, while from a
    foot 2^100 times as large as two others both their edges were the foot itself and the normal was of any direction.
    The facet table's sign is of the table's own order; each exchange that sorts the corners turns it over, and so does
    each corner the foot is brought before. Each edge is brought into [1, 2) by a power of two (exact) before the
    determinants, because elimination with row pivots is right to rounding only against its largest row; the cofactors
    then all carry one power of two, which the unit normal and the offset do not see and the area gets back (`scale2_cell`).
    `a`: the dim - 1 edges, then a minor of them, then the normal."""
    var dim = at.dim
    var row = at.vert + t * dim
    var outside = h[at.f * dim * 2 + f] > 0
    for c in range(1, dim):
        for s in range(c):
            if h[f * dim + s] > h[f * dim + c]:
                outside = not outside
    var first = 0  # the foot's place in the row
    var least = UInt64(0)
    for r in range(dim):
        var most = UInt64(0)  # (words without their signs order as the sizes do)
        for c in range(dim):
            most = max(most, dabs(points[Int(i32[row + r]) * dim + c]))
        if r == 0 or most < least:
            least = most
            first = r
    var foot = Int(i32[row + first])
    if first % 2 == 1:
        outside = not outside
    var minor = (dim - 1) * dim
    var normal = minor + (dim - 1) * (dim - 1)
    var back = 0  # the power of two the true cofactors have over the ones computed
    for r in range(dim - 1):
        var w = Int(i32[row + (r if r < first else r + 1)])
        var top = 0
        for c in range(dim):
            var gap = dsub(points[w * dim + c], points[foot * dim + c])
            a[r * dim + c] = gap
            top = max(top, Int((gap >> 52) & UInt64(0x7FF)))
        var shift = unit_shift(top)
        var unit = pow2_word(shift)
        for c in range(dim):
            a[r * dim + c] = dmul(a[r * dim + c], unit)
        back -= shift
    var square = D64_ZERO
    for c in range(dim):
        for r in range(dim - 1):
            var to = 0
            for s in range(dim):
                if s != c:
                    a[minor + r * (dim - 1) + to] = a[r * dim + s]
                    to += 1
        var d = det_cell(a.unsafe_offset(minor), dim - 1)
        if ((dim - 1 + c) % 2 == 0) != outside:
            d = dneg(d)
        a[normal + c] = d
        square = dadd(square, dmul(d, d))
    var length = dsqrt(square)
    var offset = D64_ZERO
    for c in range(dim):
        var part = ddiv(a[normal + c], length)
        u[at.face + t * (dim + 1) + c] = dcanon0(part)
        offset = dsub(offset, dmul(part, points[foot * dim + c]))
    u[at.face + t * (dim + 1) + dim] = dcanon0(offset)
    var under = D64_ONE  # (dim - 1)!
    for k in range(2, dim):
        under = dmul(under, dfrom_int(k))
    u[at.area + t] = dcanon0(ddiv(scale2_cell(length, back), under))


@always_inline
def volume_cell[ou: MutOrigin, oq: Origin, //](
    res: MutPointer[UInt64, ou], primes: Pointer[UInt64, oq], count: Int, dim: Int, unit: Int
) -> UInt64:
    """The float64 volume of a hull from the residues res[0 .. count) of V = dim! times it in units of 2^(unit dim): V is
    a whole number, 0 or more and below the primes' product (the hull lies in the box of its coordinates, whose size times
    dim! the primes of a determinant hold), so V = d_0 + p_0 (d_1 + p_1 (d_2 + ..)) with digits 0 <= d_i < p_i (Garner;
    they take the residues' places). The digits are summed from the highest in float64, the sum kept in [1, 2) with its
    power of two beside it so that no size of V overflows: every term is 0 or more, each step rounds twice, and the
    result is right to 2 (count + 2) units in the last place. One thread, once a hull: count^2 / 2 inverses."""
    for i in range(count):
        var q = primes[i]
        var v = res[i]
        for j in range(i):
            v = mod_mul((v + q - res[j] % q) % q, mod_pow(primes[j], q - 2, q), q)
        res[i] = v
    var acc = D64_ZERO  # the sum is acc 2^k
    var k = 0
    for back in range(count):
        var i = count - 1 - back
        acc = dadd(dmul(acc, dfrom_int(Int(primes[i]))), scale2_cell(dfrom_int(Int(res[i])), -k))
        if dabs(acc) != 0:
            var shift = unit_shift(Int((acc >> 52) & UInt64(0x7FF)))
            acc = dmul(acc, pow2_word(shift))
            k -= shift
    var under = D64_ONE  # dim!
    for j in range(2, dim + 1):
        under = dmul(under, dfrom_int(j))
    return ddiv(scale2_cell(acc, k + unit * dim), under)


@always_inline
def _center[oi: Origin, ou: MutOrigin, ox: Origin, oa: MutOrigin, //](
    t: Int, to: Int, at: HullAt, i32: Pointer[Int32, oi], u: MutPointer[UInt64, ou], points: Pointer[UInt64, ox],
    a: MutPointer[UInt64, oa],
):
    """The circumcenter of simplex t as Voronoi vertex `to`: x_0 + y with 2 (x_r - x_0) . y = |x_r - x_0|^2, by elimination
    with row pivots, x_0 the simplex's lowest point and the rows its others, ascending (a Voronoi answer never turns a
    row): the float64 operations of core/d64_words.mojo in this order.

    EACH EQUATION AT ONE SIZE (lane w794). Equation r is multiplied by the power of two that brings its edge into [1, 2)
    (exact: the left side is twice the scaled edge, the right side the sum of scaled times unscaled coordinates, whose
    products are the squares' own digits), because elimination with row pivots is right to rounding only when no row is
    much larger than another: the points (0, 0), (1, 2^60), (1, 1) gave the pivot to the first equation and the vertex
    (0, 2^59) for (1/2 - 2^59, 2^59 + 1/2). With the rows at one size the elimination is backward stable: the vertex is
    that of points moved by a few units in the last place of the largest coordinate of the simplex's edges. A coordinate
    of the vertex that is many times smaller than another has no more than that (float64 cannot give it without the
    whole numbers; SciPy's has less). `a`: the equations, then y (which holds an edge while its equation is made)."""
    var d = at.given
    var y = d * (d + 1)
    var foot = Int(i32[at.vert + t * at.dim])
    for r in range(d):
        var w = Int(i32[at.vert + t * at.dim + r + 1])
        var top = 0
        for c in range(d):
            var gap = dsub(points[w * d + c], points[foot * d + c])
            a[y + c] = gap
            top = max(top, Int((gap >> 52) & UInt64(0x7FF)))
        var unit = pow2_word(unit_shift(top))
        var square = D64_ZERO
        for c in range(d):
            var part = dmul(a[y + c], unit)
            a[r * (d + 1) + c] = dadd(part, part)
            square = dadd(square, dmul(part, a[y + c]))
        a[r * (d + 1) + d] = square
    for k in range(d):
        var pivot = k
        for r in range(k + 1, d):
            if dabs(a[r * (d + 1) + k]) > dabs(a[pivot * (d + 1) + k]):
                pivot = r
        for c in range(d + 1):
            var swapped = a[k * (d + 1) + c]
            a[k * (d + 1) + c] = a[pivot * (d + 1) + c]
            a[pivot * (d + 1) + c] = swapped
        for r in range(k + 1, d):
            var scale = ddiv(a[r * (d + 1) + k], a[k * (d + 1) + k])
            for c in range(k, d + 1):
                a[r * (d + 1) + c] = dsub(a[r * (d + 1) + c], dmul(scale, a[k * (d + 1) + c]))
    for back in range(d):
        var r = d - 1 - back
        var s = a[r * (d + 1) + d]
        for c in range(r + 1, d):
            s = dsub(s, dmul(a[r * (d + 1) + c], a[y + c]))
        a[y + r] = ddiv(s, a[r * (d + 1) + r])
    for c in range(d):
        u[at.center + to * d + c] = dcanon0(dadd(points[foot * d + c], a[y + c]))


# ---------------------------------------------------------------- the steps


@always_inline
def tab_item[
    oh: Origin, oi: MutOrigin, ou: MutOrigin, ok: MutOrigin, ov: MutOrigin, ox: Origin, om: Origin, os: Origin,
    oq: Origin, op: Origin, oa: MutOrigin, //, STEP: Int,
](
    t: Int, at: HullAt, a0: Int, a1: Int, pole: Int, width_of_powers: Int, count: Int, all: Int, h: Pointer[Int32, oh],
    i32: MutPointer[Int32, oi], u: MutPointer[UInt64, ou], keys: MutPointer[UInt32, ok], vals: MutPointer[UInt32, ov],
    points: Pointer[UInt64, ox], mant: Pointer[Int64, om], shift: Pointer[Int32, os],
    primes: Pointer[UInt64, oq], powers: Pointer[UInt64, op], a: MutPointer[UInt64, oa],
):
    """Item t of a step (the TAB_* words above). `h`: the facets; `i32`, `u`: the arenas; `keys`, `vals`: what is sorted;
    then the points' arrays and the primes' tables (`count` primes hold a determinant, `all` a minor of normals); `a`:
    scratch of the heavy steps."""
    var n = at.n
    var dim = at.dim
    comptime if STEP == TAB_PICK:
        var has = False
        for c in range(dim):
            if Int(h[t * dim + c]) == n:
                has = True
        i32[at.mark + t] = Int32(1) if has == (a0 != 0) else Int32(0)
        i32[at.number + t] = Int32(-1)
    elif STEP == TAB_ROW:
        if i32[at.mark + t] == 0:
            return
        var r = Int(i32[at.pos + t])
        for c in range(dim):
            var x = h[t * dim + c]
            if Int(x) == n:
                continue
            var place = 0  # (the point at infinity has the highest number)
            for s in range(dim):
                if h[t * dim + s] < x:
                    place += 1
            i32[at.row + r * a0 + place] = x
            i32[at.across + r * a0 + place] = h[at.f * dim + t * dim + c]
        i32[at.from_facet + r] = Int32(t)
    elif STEP == TAB_ROW_KEY:
        if a1 == a0 - 1:
            vals[t] = UInt32(t)
        keys[t] = UInt32(i32[at.row + Int(vals[t]) * a0 + a1])
    elif STEP == TAB_ROW_PUT:
        var r = Int(vals[t])
        var to = at.other if a1 != 0 else at.vert
        for c in range(a0):
            i32[to + t * a0 + c] = i32[at.row + r * a0 + c]
        var f = i32[at.from_facet + r]
        i32[at.facet + t] = f
        i32[at.number + Int(f)] = Int32(t)
    elif STEP == TAB_CROSS:
        var r = Int(vals[t])
        for c in range(a0):
            i32[at.nbr + t * a0 + c] = i32[at.number + Int(i32[at.across + r * a0 + c])]
    elif STEP == TAB_HOLD_KEY:
        vals[t] = UInt32(t)
        keys[t] = UInt32(i32[at.vert + t])
    elif STEP == TAB_HOLD:
        i32[at.hold + t] = Int32(Int(vals[t]) // dim)
        i32[at.own + t] = Int32(keys[t])
    elif STEP == TAB_PTR:
        var begin = _below(keys, a0, UInt32(t))
        if a1 != 0:
            i32[at.iptr + t] = i32[at.pos + begin]
        else:
            i32[at.ptr + t] = Int32(begin)
    elif STEP == TAB_ONE:
        var begin = i32[at.ptr + t]
        i32[at.one + t] = i32[at.hold + Int(begin)] if begin < i32[at.ptr + t + 1] else Int32(-1)
    elif STEP == TAB_PAIR_KEY:
        if a1 == 1:
            vals[t] = UInt32(t)
        var x = 0
        var y = 0
        var r = _pair_columns(Int(vals[t]), dim, x, y)
        keys[t] = UInt32(i32[at.vert + r * dim + (y if a1 == 1 else x)])
    elif STEP == TAB_PAIR_NEW:
        var x = 0
        var y = 0
        var r = _pair_columns(Int(vals[t]), dim, x, y)
        var fresh = t == 0 or keys[t - 1] != keys[t]
        if not fresh:
            var before = _pair_columns(Int(vals[t - 1]), dim, x, y)
            var other = i32[at.vert + before * dim + y]
            _ = _pair_columns(Int(vals[t]), dim, x, y)
            fresh = other != i32[at.vert + r * dim + y]
        i32[at.mark + t] = Int32(1) if fresh else Int32(0)
    elif STEP == TAB_PAIR_PUT:
        if i32[at.mark + t] != 0:
            var x = 0
            var y = 0
            var r = _pair_columns(Int(vals[t]), dim, x, y)
            i32[at.item + Int(i32[at.pos + t])] = i32[at.vert + r * dim + y]
    elif STEP == TAB_ORIENT:
        # the point at infinity is inside, so in the facet's own order the triangle's turn is the other way than `pole`
        # times the sign outside; each exchange that sorts its points turns it over
        var f = Int(i32[at.facet + t])
        var left = Int(h[at.f * dim * 2 + f]) * pole < 0
        for c in range(1, 3):
            for s in range(c):
                if h[f * dim + s] > h[f * dim + c]:
                    left = not left
        if not left:
            var w = i32[at.vert + 3 * t + 1]
            i32[at.vert + 3 * t + 1] = i32[at.vert + 3 * t + 2]
            i32[at.vert + 3 * t + 2] = w
            w = i32[at.nbr + 3 * t + 1]
            i32[at.nbr + 3 * t + 1] = i32[at.nbr + 3 * t + 2]
            i32[at.nbr + 3 * t + 2] = w
    elif STEP == TAB_CORNER:
        var begin = Int(i32[at.ptr + t])
        var end = Int(i32[at.ptr + t + 1])
        var corner = False
        if end - begin >= dim:
            for which in range(all):
                var q = primes[which]
                var rank = 0
                for e in range(begin, end):  # the point's facets
                    if normal_cell(i32.unsafe_offset(at.vert), Int(i32[at.hold + e]), dim, n, at.given, pole, mant, shift,
                                   powers, width_of_powers, which, q, a, _row_words(a, dim)):
                        rank = rank_cell(_row_words(a, dim), _held_words(a, dim), rank, dim, dim,
                                         q)
                        if rank == dim:
                            break
                if rank == dim:
                    corner = True
                    break
        i32[at.one + t] = Int32(1) if corner else Int32(0)
        if end > begin and not corner:
            i32[at.word] = Int32(1)
    elif STEP == TAB_USED:
        i32[at.mark + t] = Int32(1) if i32[at.ptr + t + 1] > i32[at.ptr + t] else Int32(0)
    elif STEP == TAB_USED_PUT:
        if i32[at.mark + t] != 0:
            i32[at.other + Int(i32[at.pos + t])] = Int32(t)
    elif STEP == TAB_NEXT:
        # outside is to the left of the way from the facet's first corner to its second when the sign there is 1
        var f = Int(i32[at.facet + t])
        var ahead = h[at.f * dim * 2 + f] < 0
        var here = h[2 * f] if ahead else h[2 * f + 1]
        var there = h[2 * f + 1] if ahead else h[2 * f]
        var stop = there == i32[at.vert]  # the first row's first point is the lowest corner, where the round begins
        i32[at.hop + Int(here)] = here if stop else there
        i32[at.hop + n + Int(here)] = Int32(0) if stop else Int32(1)
    elif STEP == TAB_JUMP:
        if i32[at.ptr + t + 1] == i32[at.ptr + t]:
            return
        var src = at.hop + 2 * n * a0
        var dst = at.hop + 2 * n * (1 - a0)
        var next = Int(i32[src + t])
        i32[dst + t] = i32[src + next]
        i32[dst + n + t] = i32[src + n + t] + i32[src + n + next]
    elif STEP == TAB_PLACE:
        if i32[at.ptr + t + 1] > i32[at.ptr + t]:
            i32[at.other + a1 - 1 - Int(i32[at.hop + 2 * n * a0 + n + t])] = Int32(t)
    elif STEP == TAB_FACE:
        _face(t, Int(i32[at.facet + t]), at, h, i32, u, points, a)
    elif STEP == TAB_SUM_PART:
        var area = D64_ZERO
        for r in range(t * SUM_BLOCK, min(a0, (t + 1) * SUM_BLOCK)):  # the block's facets
            area = dadd(area, u[at.area + r])
        u[at.area_part + t] = area
    elif STEP == TAB_SUM:
        var area = u[at.area_part]
        for r in range(1, a0):  # the blocks
            area = dadd(area, u[at.area_part + r])
        u[at.area_part] = dcanon0(area)  # (published: one word for a zero and for a NaN on every column)
    elif STEP == TAB_VOL_PART:
        # dim! times the size of the simplex of a facet and one corner of the hull (the first row's first point) is the
        # facet's determinant with that corner, which lies inside or on the facet's plane: 0 or of the sign opposite to
        # the one outside. So the sizes add up as whole numbers, here modulo a prime (x_neighbors/hull_points.mojo's note)
        var block = t // count
        var which = t - block * count
        var q = primes[which]
        var apex = Int(i32[at.vert])
        var part = UInt64(0)
        for r in range(block * SUM_BLOCK, min(a0, (block + 1) * SUM_BLOCK)):  # the block's facets
            var f = Int(i32[at.facet + r])
            var d = facet_det_cell(h, f, apex, dim, n, at.given, pole, mant, shift, powers, width_of_powers, which, q, a)
            if d != 0 and h[at.f * dim * 2 + f] > 0:
                d = q - d
            part = (part + d) % q
        u[at.volume_res + t] = part
    elif STEP == TAB_VOL_FOLD:
        var q = primes[t]
        var part = u[at.volume_res + t]
        for b in range(1, a0):  # the blocks
            part = (part + u[at.volume_res + b * count + t]) % q
        u[at.volume_res + t] = part
    elif STEP == TAB_VOL:
        u[at.volume_part] = dcanon0(volume_cell(u.unsafe_offset(at.volume_res), primes, count, dim, a1))
    elif STEP == TAB_GROUP:
        i32[at.group + t] = Int32(t)
        for c in range(dim):
            i32[at.link + t * dim + c] = Int32(0)
    elif STEP == TAB_LINK:
        for c in range(dim):
            var g = Int(i32[at.nbr + t * dim + c])
            if g <= t:
                continue  # none, or the other one tests it
            var place = 0  # of the point of g that t does not hold
            for s in range(dim):
                if _place_of(i32, at.vert, dim, t, i32[at.vert + g * dim + s]) < 0:
                    place = s
            if on_plane_cell(i32.unsafe_offset(at.vert), t, Int(i32[at.vert + g * dim + place]), dim, n, at.given, pole,
                             mant, shift, powers, width_of_powers, primes, count, a):
                i32[at.link + t * dim + c] = Int32(1)
                i32[at.link + g * dim + place] = Int32(1)
    elif STEP == TAB_JOIN:
        var mine = i32[at.group + t]
        for c in range(dim):
            if i32[at.link + t * dim + c] != 0:
                var other = i32[at.group + Int(i32[at.nbr + t * dim + c])]
                if other != mine:
                    _ = Atomic.min(i32.unsafe_offset(at.group + Int(max(mine, other))), min(mine, other))
                    i32[at.word] = Int32(1)
    elif STEP == TAB_FOLLOW:
        # each label the end of its chain (a label never exceeds its place, so the chain descends)
        var x = i32[at.group + t]
        while True:
            var next = i32[at.group + Int(x)]
            if next == x:
                break
            x = next
        i32[at.group + t] = x
    elif STEP == TAB_ROOT:
        i32[at.mark + t] = Int32(1) if Int(i32[at.group + t]) == t else Int32(0)
    elif STEP == TAB_VERTEX:
        i32[at.vertex + t] = i32[at.pos + Int(i32[at.group + t])]
    elif STEP == TAB_CENTER:
        if i32[at.mark + t] != 0:
            _center(t, Int(i32[at.pos + t]), at, i32, u, points, a)
    elif STEP == TAB_EDGE_KEY:
        if a1 == 1:
            vals[t] = UInt32(t)
        var x = 0
        var y = 0
        var r = _edge_columns(Int(vals[t]), dim, x, y)
        keys[t] = UInt32(i32[at.vert + r * dim + (y if a1 == 1 else x)])
    elif STEP == TAB_EDGE_NEW:
        var x = 0
        var y = 0
        var r = _edge_columns(Int(vals[t]), dim, x, y)
        var mine = i32[at.vert + r * dim + y]
        var fresh = t == 0 or keys[t - 1] != keys[t]
        if not fresh:
            r = _edge_columns(Int(vals[t - 1]), dim, x, y)
            fresh = i32[at.vert + r * dim + y] != mine
        i32[at.mark + t] = Int32(1) if fresh else Int32(0)
    elif STEP == TAB_EDGE_PUT:
        var x = 0
        var y = 0
        var r = _edge_columns(Int(vals[t]), dim, x, y)
        var g = Int(i32[at.pos + t]) + Int(i32[at.mark + t]) - 1
        i32[at.entry + t] = Int32(r)
        i32[at.own + t] = Int32(g)
        if i32[at.mark + t] != 0:
            i32[at.start + g] = Int32(t)
            i32[at.pair + 2 * g] = i32[at.vert + r * dim + x]
            i32[at.pair + 2 * g + 1] = i32[at.vert + r * dim + y]
        if t == a0 - 1:
            i32[at.start + g + 1] = Int32(a0)
    elif STEP == TAB_EDGE_LIVE:
        # the subdivision has the edge, and its ridge an extent of d - 1 dimensions, exactly when the normals of the
        # lifted hull's facets around it span d directions: the simplices that hold it, and beyond each side of theirs
        # that holds it and has no simplex across, the facet with the point at infinity
        var begin = Int(i32[at.start + t])
        var end = Int(i32[at.start + t + 1])
        var p = i32[at.pair + 2 * t]
        var q = i32[at.pair + 2 * t + 1]
        var need = at.given
        var open = Int32(0)
        for e in range(begin, end):  # the edge's simplices
            var r = Int(i32[at.entry + e])
            for c in range(dim):
                var w = i32[at.vert + r * dim + c]
                if w != p and w != q and i32[at.nbr + r * dim + c] < 0:
                    open = Int32(1)
        i32[at.open + t] = open
        var live = False
        for which in range(all):
            var prime = primes[which]
            var rank = 0
            for e in range(begin, end):  # the edge's simplices
                var r = Int(i32[at.entry + e])
                var f = Int(i32[at.facet + r])
                for c in range(-1, dim):
                    var g = f
                    if c >= 0:
                        var w = h[f * dim + c]
                        if w == p or w == q or i32[at.nbr + r * dim + _place_of(i32, at.vert, dim, r, w)] >= 0:
                            continue
                        g = Int(h[at.f * dim + f * dim + c])
                    if rank < need and normal_cell(h, g, dim, n, at.given, pole, mant, shift, powers, width_of_powers,
                                                   which, prime, a, _row_words(a, dim)):
                        rank = rank_cell(_row_words(a, dim), _held_words(a, dim), rank, need,
                                         dim, prime)
                if rank == need:
                    break
            if rank == need:
                live = True
                break
        i32[at.live + t] = Int32(1) if live else Int32(0)
    elif STEP == TAB_POINT_LIVE:
        var open = Int32(0)
        for e in range(Int(i32[at.ptr + t]), Int(i32[at.ptr + t + 1])):  # the point's simplices
            var r = Int(i32[at.hold + e])
            for c in range(dim):
                if Int(i32[at.vert + r * dim + c]) != t and i32[at.nbr + r * dim + c] < 0:
                    open = Int32(1)
        i32[at.open + t] = open
        i32[at.live + t] = Int32(1)
    else:
        _list_item[STEP](t, at, a0, a1, i32, keys, vals)


@always_inline
def _list_item[oi: MutOrigin, ok: MutOrigin, ov: MutOrigin, //, STEP: Int](
    t: Int, at: HullAt, a0: Int, a1: Int, i32: MutPointer[Int32, oi], keys: MutPointer[UInt32, ok],
    vals: MutPointer[UInt32, ov],
):
    """The steps that turn lists of simplices into lists of Voronoi vertices. a0 1: the points' (their regions), 0: the
    edges' (their ridges)."""
    var dim = at.dim
    var start = at.ptr if a0 != 0 else at.start
    var entry = at.hold if a0 != 0 else at.entry
    comptime if STEP == TAB_RING:
        var begin = Int(i32[start + t])
        var count = Int(i32[start + t + 1]) - begin
        if count == 0 or i32[at.live + t] == 0:
            return
        var p = Int32(t) if a0 != 0 else i32[at.pair + 2 * t]
        var q = Int32(-1) if a0 != 0 else i32[at.pair + 2 * t + 1]
        var first = Int(i32[entry + begin])
        var leave = Int32(-1)
        for c in range(dim):
            var w = i32[at.vert + first * dim + c]
            if w != p and w != q:
                leave = w
        var last = first
        if not _walk[True](at, i32, first, p, q, leave, begin, count, last):
            var end = last  # an open fan is walked again, back from its end, away from its hull side
            for c in range(dim):
                var w = i32[at.vert + end * dim + c]
                if w != p and w != q and i32[at.nbr + end * dim + c] >= 0:
                    leave = w
            _ = _walk[True](at, i32, end, p, q, leave, begin, count, last)
    elif STEP == TAB_LIST_KEY:
        if a1 == 1:
            vals[t] = UInt32(t)
            keys[t] = UInt32(i32[at.vertex + Int(i32[entry + t])])
        else:
            keys[t] = UInt32(i32[at.own + Int(vals[t])])
    elif STEP == TAB_LIST_PUT:
        i32[at.ring + t] = i32[at.vertex + Int(i32[entry + Int(vals[t])])]
    elif STEP == TAB_LIST_HEAD:
        i32[at.mark + Int(i32[start + t]) + t] = i32[at.open + t] if i32[at.live + t] != 0 else Int32(0)
    elif STEP == TAB_LIST_NEW:
        var g = Int(i32[at.own + t])
        var begin = Int(i32[start + g])
        var fresh = i32[at.live + g] != 0
        if fresh and t > begin:
            # (equal vertices stand next to each other; around a ring the last can be the first again)
            var v = i32[at.ring + t]
            fresh = v != i32[at.ring + t - 1] and v != i32[at.ring + begin]
        i32[at.mark + t + g + 1] = Int32(1) if fresh else Int32(0)
    elif STEP == TAB_HEAD_PUT:
        var slot = Int(i32[start + t]) + t
        if i32[at.mark + slot] != 0:
            i32[at.item + Int(i32[at.pos + slot])] = Int32(-1)
    elif STEP == TAB_ITEM_PUT:
        var slot = t + Int(i32[at.own + t]) + 1
        if i32[at.mark + slot] != 0:
            i32[at.item + Int(i32[at.pos + slot])] = i32[at.ring + t]
    elif STEP == TAB_LIVE_MARK:
        # the lists' beginnings, before the running sum of the lists themselves takes the sums' place
        i32[at.begin + t] = i32[at.pos + Int(i32[start + t]) + t]
        i32[at.mark + t] = i32[at.live + t]
    else:
        comptime assert STEP == TAB_LIVE_PUT
        if i32[at.mark + t] != 0:
            var g = Int(i32[at.pos + t])
            i32[at.iptr + g] = i32[at.begin + t]
            if a0 == 0:
                i32[at.pairs + 2 * g] = i32[at.pair + 2 * t]
                i32[at.pairs + 2 * g + 1] = i32[at.pair + 2 * t + 1]


# ---------------------------------------------------------------- the answers


trait HullExec:
    """Where the steps run, on the facets of the hull it has found."""

    def places(self) -> HullAt:
        ...

    def run[STEP: Int](mut self, count: Int, a0: Int, a1: Int) raises:
        """The step's items 0 .. count - 1 (none: nothing)."""
        ...

    def sort(mut self, count: Int, bound: Int) raises:
        """The first `count` of `vals` by their `keys`, all below `bound`; equal keys keep their order."""
        ...

    def total(mut self, count: Int) raises -> Int:
        """`pos`: the running sum of the first `count` of `mark` (count + 1 words); the last."""
        ...

    def clear(mut self) raises:
        """The step word to 0."""
        ...

    def word(mut self) raises -> Bool:
        """Whether a step since `clear` set the step word."""
        ...

    def ints(mut self, at: Int, count: Int) raises -> List[Int32]:
        ...

    def numbers(mut self, at: Int, count: Int) raises -> List[UInt64]:
        """Float64 numbers, as their words."""
        ...

    def again(mut self) raises:
        """The hull once more, of the points whose word in `one` is not 0 alone."""
        ...

    def unit(self) -> Int:
        """The power of two of a unit of the points' whole numbers."""
        ...


struct HullAnswer(Movable):
    var vertices: List[Int32]
    var simplices: List[Int32]
    var neighbors: List[Int32]
    var equations: List[UInt64]  # (float64 numbers here are their words)
    var area: List[UInt64]
    var volume: List[UInt64]

    def __init__(out self):
        self.vertices = List[Int32]()
        self.simplices = List[Int32]()
        self.neighbors = List[Int32]()
        self.equations = List[UInt64]()
        self.area = List[UInt64]()
        self.volume = List[UInt64]()


struct DelaunayAnswer(Movable):
    var simplices: List[Int32]
    var neighbors: List[Int32]
    var outline: List[Int32]
    var one: List[Int32]  # a simplex of each point: the lowest
    var near_ptr: List[Int32]
    var near: List[Int32]

    def __init__(out self):
        self.simplices = List[Int32]()
        self.neighbors = List[Int32]()
        self.outline = List[Int32]()
        self.one = List[Int32]()
        self.near_ptr = List[Int32]()
        self.near = List[Int32]()


struct VoronoiAnswer(Movable):
    """The vertices (count x d), the ridges (their two points, and their vertices as lists with -1 for one at infinity) and
    each point's region as such a list."""
    var vertices: List[UInt64]  # float64 numbers' words
    var ridge_points: List[Int32]
    var ridge_ptr: List[Int32]
    var ridges: List[Int32]
    var region_ptr: List[Int32]
    var regions: List[Int32]

    def __init__(out self):
        self.vertices = List[UInt64]()
        self.ridge_points = List[Int32]()
        self.ridge_ptr = List[Int32]()
        self.ridges = List[Int32]()
        self.region_ptr = List[Int32]()
        self.regions = List[Int32]()


def _rows[E: HullExec](mut e: E, outer: Bool) raises -> Int:
    """The rows of the facets without the point at infinity, or (`outer`) of those with it, that point left out."""
    var at = e.places()
    var width = at.dim - 1 if outer else at.dim
    e.run[TAB_PICK](at.f, 1 if outer else 0, 0)
    var m = e.total(at.f)
    e.run[TAB_ROW](at.f, width, 0)
    for back in range(width):  # driver-loop: over a row's words, the last one first
        e.run[TAB_ROW_KEY](m, width, width - 1 - back)
        e.sort(m, at.n)
    e.run[TAB_ROW_PUT](m, width, 1 if outer else 0)
    if not outer:
        e.run[TAB_CROSS](m, width, 0)
    return m


def _holds[E: HullExec](mut e: E, m: Int) raises:
    """The rows that hold each point, ascending."""
    var at = e.places()
    e.run[TAB_HOLD_KEY](m * at.dim, 0, 0)
    e.sort(m * at.dim, at.n)
    e.run[TAB_HOLD](m * at.dim, 0, 0)
    e.run[TAB_PTR](at.n + 1, m * at.dim, 0)


def hull_answer[E: HullExec](mut e: E) raises -> HullAnswer:
    """`scipy.spatial.ConvexHull`'s attributes. A point inside an edge or a face can become a vertex when it is taken before
    the corners around it. A vertex is a corner exactly when the normals of its facets span the space (exact, in every
    dimension); when one is not, the hull is made again of the corners alone."""
    var m = _rows(e, False)
    _holds(e, m)
    e.clear()
    e.run[TAB_CORNER](e.places().n, 0, 0)
    if e.word():
        e.again()
        m = _rows(e, False)
        _holds(e, m)
    var at = e.places()
    var corners = m
    if at.dim == 2:  # counterclockwise from the lowest number: each corner's distance to the end of the round, doubled up
        e.run[TAB_NEXT](m, 0, 0)
        var flip = 0
        var reach = 1
        while reach < m:  # driver-loop: over the doublings
            e.run[TAB_JUMP](at.n, flip, 0)
            flip = 1 - flip
            reach *= 2
        e.run[TAB_PLACE](at.n, flip, m)
    else:
        e.run[TAB_USED](at.n, 0, 0)
        corners = e.total(at.n)
        e.run[TAB_USED_PUT](at.n, 0, 0)
    e.run[TAB_FACE](m, 0, 0)
    var blocks = (m + SUM_BLOCK - 1) // SUM_BLOCK
    e.run[TAB_SUM_PART](blocks, m, 0)
    e.run[TAB_SUM](1, blocks, 0)
    e.run[TAB_VOL_PART](blocks * at.primes, m, 0)
    e.run[TAB_VOL_FOLD](at.primes, blocks, 0)
    e.run[TAB_VOL](1, 0, e.unit())
    var got = HullAnswer()
    got.vertices = e.ints(at.other, corners)
    got.simplices = e.ints(at.vert, m * at.dim)
    got.neighbors = e.ints(at.nbr, m * at.dim)
    got.equations = e.numbers(at.face, m * (at.dim + 1))
    got.area = e.numbers(at.area_part, 1)
    got.volume = e.numbers(at.volume_part, 1)
    return got^


def delaunay_answer[E: HullExec](mut e: E) raises -> DelaunayAnswer:
    """`scipy.spatial.Delaunay`'s attributes."""
    var at = e.places()
    var got = DelaunayAnswer()
    var outer = _rows(e, True)
    got.outline = e.ints(at.other, outer * (at.dim - 1))
    var m = _rows(e, False)
    _holds(e, m)
    e.run[TAB_ONE](at.n, 0, 0)
    got.one = e.ints(at.one, at.n)
    # the points that share a simplex with each point, ascending
    var pairs = m * at.dim * (at.dim - 1)
    e.run[TAB_PAIR_KEY](pairs, 0, 1)
    e.sort(pairs, at.n)
    e.run[TAB_PAIR_KEY](pairs, 0, 0)
    e.sort(pairs, at.n)
    e.run[TAB_PAIR_NEW](pairs, 0, 0)
    var count = e.total(pairs)
    e.run[TAB_PAIR_PUT](pairs, 0, 0)
    e.run[TAB_PTR](at.n + 1, pairs, 1)
    got.near = e.ints(at.item, count)
    got.near_ptr = e.ints(at.iptr, at.n + 1)
    if at.given == 2:
        e.run[TAB_ORIENT](m, 0, 0)
    got.simplices = e.ints(at.vert, m * at.dim)
    got.neighbors = e.ints(at.nbr, m * at.dim)
    return got^


def _lists[E: HullExec](
    mut e: E, points: Bool, entries: Int, lists: Int, vertices: Int, ordered: Bool, mut ptr: List[Int32],
    mut items: List[Int32],
) raises -> Int:
    """The Voronoi vertices of each point's simplices, or of each edge's, without repeats: in their order around the point
    or the edge (`ordered`), else ascending; -1 before them when they reach infinity. The number of lists kept."""
    var at = e.places()
    var which = 1 if points else 0
    if ordered:
        e.run[TAB_RING](lists, which, 0)
    else:
        e.run[TAB_LIST_KEY](entries, which, 1)
        e.sort(entries, vertices)
        e.run[TAB_LIST_KEY](entries, which, 0)
        e.sort(entries, lists)
        e.run[TAB_LIST_PUT](entries, which, 0)
    e.run[TAB_LIST_HEAD](lists, which, 0)
    e.run[TAB_LIST_NEW](entries, which, 0)
    var count = e.total(entries + lists)
    e.run[TAB_HEAD_PUT](lists, which, 0)
    e.run[TAB_ITEM_PUT](entries, which, 0)
    items = e.ints(at.item, count)
    e.run[TAB_LIVE_MARK](lists, which, 0)
    var kept = e.total(lists)
    e.run[TAB_LIVE_PUT](lists, which, 0)
    ptr = e.ints(at.iptr, kept)
    ptr.append(Int32(count))
    return kept


def voronoi_answer[E: HullExec](mut e: E) raises -> VoronoiAnswer:
    """`scipy.spatial.Voronoi`'s attributes: a vertex a set of simplices on one sphere (joined where a simplex's opposite
    point lies on its neighbour's sphere, exactly), numbered by its lowest simplex; a ridge a pair of points that is an edge
    of the subdivision, the pairs in lexicographic order; a region a point's vertices. In the plane a region's vertices, and
    in space a ridge's, stand in their order around it; else ascending."""
    var at = e.places()
    var d = at.given
    var m = _rows(e, False)
    _holds(e, m)
    e.run[TAB_GROUP](m, 0, 0)
    e.run[TAB_LINK](m, 0, 0)
    var joined = True
    while joined:  # driver-loop: until no two linked simplices are in different sets
        e.clear()
        e.run[TAB_JOIN](m, 0, 0)
        e.run[TAB_FOLLOW](m, 0, 0)
        joined = e.word()
    e.run[TAB_ROOT](m, 0, 0)
    var count = e.total(m)
    e.run[TAB_VERTEX](m, 0, 0)
    e.run[TAB_CENTER](m, 0, 0)
    var got = VoronoiAnswer()
    got.vertices = e.numbers(at.center, count * d)
    e.run[TAB_POINT_LIVE](at.n, 0, 0)
    _ = _lists(e, True, m * at.dim, at.n, count, d == 2, got.region_ptr, got.regions)
    var edges = m * at.dim * (at.dim - 1) // 2
    e.run[TAB_EDGE_KEY](edges, 0, 1)
    e.sort(edges, at.n)
    e.run[TAB_EDGE_KEY](edges, 0, 0)
    e.sort(edges, at.n)
    e.run[TAB_EDGE_NEW](edges, 0, 0)
    var pairs = e.total(edges)
    e.run[TAB_EDGE_PUT](edges, edges, 0)
    e.run[TAB_EDGE_LIVE](pairs, 0, 0)
    var ridges = _lists(e, False, edges, pairs, count, d == 3, got.ridge_ptr, got.ridges)
    got.ridge_points = e.ints(at.pairs, 2 * ridges)
    return got^
