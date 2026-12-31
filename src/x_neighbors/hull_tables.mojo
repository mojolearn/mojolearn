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
from cholesky.trsm_cell import trsm_term_d64
from core.atan_d64 import datan2_words
from core.d64_math import D64_PI
from core.d64_words import (
    D64_HALF, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, dcanon0, ddiv, dfrom_int, dge, dgt, dle, dlt, dmul, dneg, dsqrt,
    dsub,
)
from x_neighbors.hull_points import (
    facet_det_cell, mod_mul, mod_pow, normal_cell, on_plane_cell, pow2_word, rank_cell, scale2_cell, sign_cell,
    unit_shift,
)

comptime HULL_KIND_HULL = 0
comptime HULL_KIND_DELAUNAY = 1
comptime HULL_KIND_VORONOI = 2
#: lane w807. A hull with its facets' planes AND the sets of facets in one plane (`SphericalVoronoi`,
#: `HalfspaceIntersection`): what kinds 0 and 2 each have. `HullAt` reads the kinds by their bits (its note).
comptime HULL_KIND_SPHERE = 3
#: a triangulation that further points are located in (`tsearch`)
comptime HULL_KIND_SEARCH = 5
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
# lane w807: `SphericalVoronoi`, `HalfspaceIntersection` and `tsearch` (`_more_item`)
comptime TAB_SELF = 46  # a facet: the vertex it stands for is its own number (the rings of a sphere's regions)
comptime TAB_SPH_NEAR = 47  # a facet: whether two of its points are within the threshold of each other
comptime TAB_SPH_POINT = 48  # a point: a0 0: whether no facet holds it; a0 1: whether it is off the sphere
comptime TAB_SPH_VERTEX = 49  # a facet: the radius times its normal, from the center
comptime TAB_SPH_RING = 50  # a point of space: its facets in their order around it
comptime TAB_SPH_AREA = 51  # a point: the size of its region (a0: the dimensions, 2 or 3)
comptime TAB_HS_ROOT = 52  # a set's lowest facet: the set's plane, and the point where its halfspaces meet
comptime TAB_FL_KEY = 53  # an entry of the rows: its point (a1 1), then the set of its facet
comptime TAB_FL_NEW = 54  # whether a sorted entry is another point or another set than the one before it
comptime TAB_FL_PUT = 55
comptime TAB_FL_PTR = 56  # a set: where its points begin (a0 entries)
comptime TAB_FIND = 57  # a further point: the lowest simplex that holds it (a0: the first such point and, above 32 bits,
#                         the number of simplices; a1: the float test's bound, a float64 word)

#: what `sphere_answer` and `halfspace_answer` are given at `HullAt.extra`: the center (the interior point), `dim` words,
#: then these
comptime PARAM_RADIUS = 0
comptime PARAM_NEAR = 1  # the threshold times the radius
comptime PARAM_NEAR2 = 2  # its square
comptime PARAM_RADIUS2 = 3
comptime PARAM_WORDS = 8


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
            or step == TAB_VOL_PART or step == TAB_FIND)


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
    var more: Int  # where each set of facets' points begin (kind 3)
    var word: Int
    var ints: Int
    # 64-bit words
    var face: Int
    var area: Int
    var area_part: Int
    var volume_part: Int  # one word: the volume
    var volume_res: Int  # a residue of the volume for each block of facets and prime
    var center: Int
    var extra: Int  # kind 3: the parameters (dim + PARAM_WORDS), the sets' planes (f x (dim + 1)), the regions' sizes (n)
    var digit: Int  # kind 5: a further point's digits of a determinant (`primes` each)
    var words: Int

    @always_inline
    def __init__(out self, n: Int, given: Int, dim: Int, f: Int, kind: Int, primes: Int):
        """THE KINDS BY THEIR BITS (lane w807). Kinds 0 and 3 have the planes (`on_hull`), kinds 2 and 3 the sets of
        facets (`on_cells`), kind 5 the digits: three whole-number operations in the place of the two compares that
        stood here, and no branch (a GPU thread makes this value once a launch)."""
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
        var on_hull = 1 ^ ((kind ^ (kind >> 1)) & 1)
        var on_cells = (kind >> 1) & 1
        var on_both = on_hull & on_cells
        var on_search = (kind >> 2) & 1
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
        self.more = self.pairs + 2 * edges
        self.word = self.more + (f + 1) * on_both
        self.ints = self.word + 1
        var blocks = (f + SUM_BLOCK - 1) // SUM_BLOCK
        self.face = 0
        self.area = f * (dim + 1) * on_hull
        self.area_part = self.area + f * on_hull
        self.volume_part = self.area_part + blocks + 1
        self.volume_res = self.volume_part + 1
        self.center = self.volume_res + (blocks + 1) * primes * on_hull
        self.extra = self.center + f * given * on_cells
        self.digit = self.extra + (dim + PARAM_WORDS + f * (dim + 1) + n) * on_both
        self.words = self.digit + n * primes * on_search


# ---------------------------------------------------------------- what the steps share


@always_inline
def _place_of[oi: Origin, //](i32: Pointer[Int32, oi], vert: Int, width: Int, row: Int, point: Int32) -> Int:
    """The column of a point in a row (-1: not there)."""
    for c in range(width):
        if i32[unsafe_offset=vert + row * width + c] == point:
            return c
    return -1


@always_inline
def _below[ok: Origin, //](keys: Pointer[UInt32, ok], count: Int, value: UInt32) -> Int:
    """How many of the `count` ascending words are below `value`."""
    var low = 0
    var high = count
    while low < high:
        var middle = (low + high) // 2
        if keys[unsafe_offset=middle] < value:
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
            i32[unsafe_offset=at.ring + to + k] = i32[unsafe_offset=at.vertex + cur]
        last = cur
        var following = Int(i32[unsafe_offset=at.nbr + cur * width + _place_of(i32, at.vert, width, cur, leave)])
        if following < 0:
            return False
        if following == first:
            return True
        # the point of the present simplex that is neither held nor left is left next
        var next_leave = leave
        for c in range(width):
            var w = i32[unsafe_offset=at.vert + cur * width + c]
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
            if dabs(a[unsafe_offset=r * n + k]) > dabs(a[unsafe_offset=pivot * n + k]):  # (as whole numbers the words without their signs order as the sizes do)
                pivot = r
        if dabs(a[unsafe_offset=pivot * n + k]) == 0:
            return D64_ZERO
        if pivot != k:
            for c in range(n):
                var swapped = a[unsafe_offset=k * n + c]
                a[unsafe_offset=k * n + c] = a[unsafe_offset=pivot * n + c]
                a[unsafe_offset=pivot * n + c] = swapped
            det = dneg(det)
        det = dmul(det, a[unsafe_offset=k * n + k])
        for r in range(k + 1, n):
            var scale = ddiv(a[unsafe_offset=r * n + k], a[unsafe_offset=k * n + k])
            for c in range(k + 1, n):
                a[unsafe_offset=r * n + c] = dsub(a[unsafe_offset=r * n + c], dmul(scale, a[unsafe_offset=k * n + c]))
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
    var outside = h[unsafe_offset=at.f * dim * 2 + f] > 0
    for c in range(1, dim):
        for s in range(c):
            if h[unsafe_offset=f * dim + s] > h[unsafe_offset=f * dim + c]:
                outside = not outside
    var first = 0  # the foot's place in the row
    var least = UInt64(0)
    for r in range(dim):
        var most = UInt64(0)  # (words without their signs order as the sizes do)
        for c in range(dim):
            most = max(most, dabs(points[unsafe_offset=Int(i32[unsafe_offset=row + r]) * dim + c]))
        if r == 0 or most < least:
            least = most
            first = r
    var foot = Int(i32[unsafe_offset=row + first])
    if first % 2 == 1:
        outside = not outside
    var minor = (dim - 1) * dim
    var normal = minor + (dim - 1) * (dim - 1)
    var back = 0  # the power of two the true cofactors have over the ones computed
    for r in range(dim - 1):
        var w = Int(i32[unsafe_offset=row + (r if r < first else r + 1)])
        var top = 0
        for c in range(dim):
            var gap = dsub(points[unsafe_offset=w * dim + c], points[unsafe_offset=foot * dim + c])
            a[unsafe_offset=r * dim + c] = gap
            top = max(top, Int((gap >> 52) & UInt64(0x7FF)))
        var shift = unit_shift(top)
        var unit = pow2_word(shift)
        for c in range(dim):
            a[unsafe_offset=r * dim + c] = dmul(a[unsafe_offset=r * dim + c], unit)
        back -= shift
    var square = D64_ZERO
    for c in range(dim):
        for r in range(dim - 1):
            var to = 0
            for s in range(dim):
                if s != c:
                    a[unsafe_offset=minor + r * (dim - 1) + to] = a[unsafe_offset=r * dim + s]
                    to += 1
        var d = det_cell(a.unsafe_offset(minor), dim - 1)
        if ((dim - 1 + c) % 2 == 0) != outside:
            d = dneg(d)
        a[unsafe_offset=normal + c] = d
        square = dadd(square, dmul(d, d))
    var length = dsqrt(square)
    var offset = D64_ZERO
    for c in range(dim):
        var part = ddiv(a[unsafe_offset=normal + c], length)
        u[unsafe_offset=at.face + t * (dim + 1) + c] = dcanon0(part)
        offset = dsub(offset, dmul(part, points[unsafe_offset=foot * dim + c]))
    u[unsafe_offset=at.face + t * (dim + 1) + dim] = dcanon0(offset)
    var under = D64_ONE  # (dim - 1)!
    for k in range(2, dim):
        under = dmul(under, dfrom_int(k))
    u[unsafe_offset=at.area + t] = dcanon0(ddiv(scale2_cell(length, back), under))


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
        var q = primes[unsafe_offset=i]
        var v = res[unsafe_offset=i]
        for j in range(i):
            v = mod_mul((v + q - res[unsafe_offset=j] % q) % q, mod_pow(primes[unsafe_offset=j], q - 2, q), q)
        res[unsafe_offset=i] = v
    var acc = D64_ZERO  # the sum is acc 2^k
    var k = 0
    for back in range(count):
        var i = count - 1 - back
        acc = dadd(dmul(acc, dfrom_int(Int(primes[unsafe_offset=i]))), scale2_cell(dfrom_int(Int(res[unsafe_offset=i])), -k))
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
    var foot = Int(i32[unsafe_offset=at.vert + t * at.dim])
    for r in range(d):
        var w = Int(i32[unsafe_offset=at.vert + t * at.dim + r + 1])
        var top = 0
        for c in range(d):
            var gap = dsub(points[unsafe_offset=w * d + c], points[unsafe_offset=foot * d + c])
            a[unsafe_offset=y + c] = gap
            top = max(top, Int((gap >> 52) & UInt64(0x7FF)))
        var unit = pow2_word(unit_shift(top))
        var square = D64_ZERO
        for c in range(d):
            var part = dmul(a[unsafe_offset=y + c], unit)
            a[unsafe_offset=r * (d + 1) + c] = dadd(part, part)
            square = dadd(square, dmul(part, a[unsafe_offset=y + c]))
        a[unsafe_offset=r * (d + 1) + d] = square
    for k in range(d):
        var pivot = k
        for r in range(k + 1, d):
            if dabs(a[unsafe_offset=r * (d + 1) + k]) > dabs(a[unsafe_offset=pivot * (d + 1) + k]):
                pivot = r
        for c in range(d + 1):
            var swapped = a[unsafe_offset=k * (d + 1) + c]
            a[unsafe_offset=k * (d + 1) + c] = a[unsafe_offset=pivot * (d + 1) + c]
            a[unsafe_offset=pivot * (d + 1) + c] = swapped
        for r in range(k + 1, d):
            var scale = ddiv(a[unsafe_offset=r * (d + 1) + k], a[unsafe_offset=k * (d + 1) + k])
            for c in range(k, d + 1):
                a[unsafe_offset=r * (d + 1) + c] = dsub(a[unsafe_offset=r * (d + 1) + c], dmul(scale, a[unsafe_offset=k * (d + 1) + c]))
    for back in range(d):
        var r = d - 1 - back
        var s = a[unsafe_offset=r * (d + 1) + d]
        for c in range(r + 1, d):
            s = trsm_term_d64(a[unsafe_offset=r * (d + 1) + c], a[unsafe_offset=y + c], s)  # (needs of w903a, item 3: one rounding, bits change)
        a[unsafe_offset=y + r] = ddiv(s, a[unsafe_offset=r * (d + 1) + r])
    for c in range(d):
        u[unsafe_offset=at.center + to * d + c] = dcanon0(dadd(points[unsafe_offset=foot * d + c], a[unsafe_offset=y + c]))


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
            if Int(h[unsafe_offset=t * dim + c]) == n:
                has = True
        i32[unsafe_offset=at.mark + t] = Int32(1) if has == (a0 != 0) else Int32(0)
        i32[unsafe_offset=at.number + t] = Int32(-1)
    elif STEP == TAB_ROW:
        if i32[unsafe_offset=at.mark + t] == 0:
            return
        var r = Int(i32[unsafe_offset=at.pos + t])
        for c in range(dim):
            var x = h[unsafe_offset=t * dim + c]
            if Int(x) == n:
                continue
            var place = 0  # (the point at infinity has the highest number)
            for s in range(dim):
                if h[unsafe_offset=t * dim + s] < x:
                    place += 1
            i32[unsafe_offset=at.row + r * a0 + place] = x
            i32[unsafe_offset=at.across + r * a0 + place] = h[unsafe_offset=at.f * dim + t * dim + c]
        i32[unsafe_offset=at.from_facet + r] = Int32(t)
    elif STEP == TAB_ROW_KEY:
        if a1 == a0 - 1:
            vals[unsafe_offset=t] = UInt32(t)
        keys[unsafe_offset=t] = UInt32(i32[unsafe_offset=at.row + Int(vals[unsafe_offset=t]) * a0 + a1])
    elif STEP == TAB_ROW_PUT:
        var r = Int(vals[unsafe_offset=t])
        var to = at.other if a1 != 0 else at.vert
        for c in range(a0):
            i32[unsafe_offset=to + t * a0 + c] = i32[unsafe_offset=at.row + r * a0 + c]
        var f = i32[unsafe_offset=at.from_facet + r]
        i32[unsafe_offset=at.facet + t] = f
        i32[unsafe_offset=at.number + Int(f)] = Int32(t)
    elif STEP == TAB_CROSS:
        var r = Int(vals[unsafe_offset=t])
        for c in range(a0):
            i32[unsafe_offset=at.nbr + t * a0 + c] = i32[unsafe_offset=at.number + Int(i32[unsafe_offset=at.across + r * a0 + c])]
    elif STEP == TAB_HOLD_KEY:
        vals[unsafe_offset=t] = UInt32(t)
        keys[unsafe_offset=t] = UInt32(i32[unsafe_offset=at.vert + t])
    elif STEP == TAB_HOLD:
        i32[unsafe_offset=at.hold + t] = Int32(Int(vals[unsafe_offset=t]) // dim)
        i32[unsafe_offset=at.own + t] = Int32(keys[unsafe_offset=t])
    elif STEP == TAB_PTR:
        var begin = _below(keys, a0, UInt32(t))
        if a1 != 0:
            i32[unsafe_offset=at.iptr + t] = i32[unsafe_offset=at.pos + begin]
        else:
            i32[unsafe_offset=at.ptr + t] = Int32(begin)
    elif STEP == TAB_ONE:
        var begin = i32[unsafe_offset=at.ptr + t]
        i32[unsafe_offset=at.one + t] = i32[unsafe_offset=at.hold + Int(begin)] if begin < i32[unsafe_offset=at.ptr + t + 1] else Int32(-1)
    elif STEP == TAB_PAIR_KEY:
        if a1 == 1:
            vals[unsafe_offset=t] = UInt32(t)
        var x = 0
        var y = 0
        var r = _pair_columns(Int(vals[unsafe_offset=t]), dim, x, y)
        keys[unsafe_offset=t] = UInt32(i32[unsafe_offset=at.vert + r * dim + (y if a1 == 1 else x)])
    elif STEP == TAB_PAIR_NEW:
        var x = 0
        var y = 0
        var r = _pair_columns(Int(vals[unsafe_offset=t]), dim, x, y)
        var fresh = t == 0 or keys[unsafe_offset=t - 1] != keys[unsafe_offset=t]
        if not fresh:
            var before = _pair_columns(Int(vals[unsafe_offset=t - 1]), dim, x, y)
            var other = i32[unsafe_offset=at.vert + before * dim + y]
            _ = _pair_columns(Int(vals[unsafe_offset=t]), dim, x, y)
            fresh = other != i32[unsafe_offset=at.vert + r * dim + y]
        i32[unsafe_offset=at.mark + t] = Int32(1) if fresh else Int32(0)
    elif STEP == TAB_PAIR_PUT:
        if i32[unsafe_offset=at.mark + t] != 0:
            var x = 0
            var y = 0
            var r = _pair_columns(Int(vals[unsafe_offset=t]), dim, x, y)
            i32[unsafe_offset=at.item + Int(i32[unsafe_offset=at.pos + t])] = i32[unsafe_offset=at.vert + r * dim + y]
    elif STEP == TAB_ORIENT:
        # the point at infinity is inside, so in the facet's own order the triangle's turn is the other way than `pole`
        # times the sign outside; each exchange that sorts its points turns it over
        var f = Int(i32[unsafe_offset=at.facet + t])
        var left = Int(h[unsafe_offset=at.f * dim * 2 + f]) * pole < 0
        for c in range(1, 3):
            for s in range(c):
                if h[unsafe_offset=f * dim + s] > h[unsafe_offset=f * dim + c]:
                    left = not left
        if not left:
            var w = i32[unsafe_offset=at.vert + 3 * t + 1]
            i32[unsafe_offset=at.vert + 3 * t + 1] = i32[unsafe_offset=at.vert + 3 * t + 2]
            i32[unsafe_offset=at.vert + 3 * t + 2] = w
            w = i32[unsafe_offset=at.nbr + 3 * t + 1]
            i32[unsafe_offset=at.nbr + 3 * t + 1] = i32[unsafe_offset=at.nbr + 3 * t + 2]
            i32[unsafe_offset=at.nbr + 3 * t + 2] = w
    elif STEP == TAB_CORNER:
        var begin = Int(i32[unsafe_offset=at.ptr + t])
        var end = Int(i32[unsafe_offset=at.ptr + t + 1])
        var corner = False
        if end - begin >= dim:
            for which in range(all):
                var q = primes[unsafe_offset=which]
                var rank = 0
                for e in range(begin, end):  # the point's facets
                    if normal_cell(i32.unsafe_offset(at.vert), Int(i32[unsafe_offset=at.hold + e]), dim, n, at.given, pole, mant, shift,
                                   powers, width_of_powers, which, q, a, _row_words(a, dim)):
                        rank = rank_cell(_row_words(a, dim), _held_words(a, dim), rank, dim, dim,
                                         q)
                        if rank == dim:
                            break
                if rank == dim:
                    corner = True
                    break
        i32[unsafe_offset=at.one + t] = Int32(1) if corner else Int32(0)
        if end > begin and not corner:
            i32[unsafe_offset=at.word] = Int32(1)
    elif STEP == TAB_USED:
        i32[unsafe_offset=at.mark + t] = Int32(1) if i32[unsafe_offset=at.ptr + t + 1] > i32[unsafe_offset=at.ptr + t] else Int32(0)
    elif STEP == TAB_USED_PUT:
        if i32[unsafe_offset=at.mark + t] != 0:
            i32[unsafe_offset=at.other + Int(i32[unsafe_offset=at.pos + t])] = Int32(t)
    elif STEP == TAB_NEXT:
        # outside is to the left of the way from the facet's first corner to its second when the sign there is 1
        var f = Int(i32[unsafe_offset=at.facet + t])
        var ahead = h[unsafe_offset=at.f * dim * 2 + f] < 0
        var here = h[unsafe_offset=2 * f] if ahead else h[unsafe_offset=2 * f + 1]
        var there = h[unsafe_offset=2 * f + 1] if ahead else h[unsafe_offset=2 * f]
        var stop = there == i32[unsafe_offset=at.vert]  # the first row's first point is the lowest corner, where the round begins
        i32[unsafe_offset=at.hop + Int(here)] = here if stop else there
        i32[unsafe_offset=at.hop + n + Int(here)] = Int32(0) if stop else Int32(1)
    elif STEP == TAB_JUMP:
        if i32[unsafe_offset=at.ptr + t + 1] == i32[unsafe_offset=at.ptr + t]:
            return
        var src = at.hop + 2 * n * a0
        var dst = at.hop + 2 * n * (1 - a0)
        var next = Int(i32[unsafe_offset=src + t])
        i32[unsafe_offset=dst + t] = i32[unsafe_offset=src + next]
        i32[unsafe_offset=dst + n + t] = i32[unsafe_offset=src + n + t] + i32[unsafe_offset=src + n + next]
    elif STEP == TAB_PLACE:
        if i32[unsafe_offset=at.ptr + t + 1] > i32[unsafe_offset=at.ptr + t]:
            i32[unsafe_offset=at.other + a1 - 1 - Int(i32[unsafe_offset=at.hop + 2 * n * a0 + n + t])] = Int32(t)
    elif STEP == TAB_FACE:
        _face(t, Int(i32[unsafe_offset=at.facet + t]), at, h, i32, u, points, a)
    elif STEP == TAB_SUM_PART:
        var area = D64_ZERO
        for r in range(t * SUM_BLOCK, min(a0, (t + 1) * SUM_BLOCK)):  # the block's facets
            area = dadd(area, u[unsafe_offset=at.area + r])
        u[unsafe_offset=at.area_part + t] = area
    elif STEP == TAB_SUM:
        var area = u[unsafe_offset=at.area_part]
        for r in range(1, a0):  # the blocks
            area = dadd(area, u[unsafe_offset=at.area_part + r])
        u[unsafe_offset=at.area_part] = dcanon0(area)  # (published: one word for a zero and for a NaN on every column)
    elif STEP == TAB_VOL_PART:
        # dim! times the size of the simplex of a facet and one corner of the hull (the first row's first point) is the
        # facet's determinant with that corner, which lies inside or on the facet's plane: 0 or of the sign opposite to
        # the one outside. So the sizes add up as whole numbers, here modulo a prime (x_neighbors/hull_points.mojo's note)
        var block = t // count
        var which = t - block * count
        var q = primes[unsafe_offset=which]
        var apex = Int(i32[unsafe_offset=at.vert])
        var part = UInt64(0)
        for r in range(block * SUM_BLOCK, min(a0, (block + 1) * SUM_BLOCK)):  # the block's facets
            var f = Int(i32[unsafe_offset=at.facet + r])
            var d = facet_det_cell(h, f, apex, dim, n, at.given, pole, mant, shift, powers, width_of_powers, which, q, a)
            if d != 0 and h[unsafe_offset=at.f * dim * 2 + f] > 0:
                d = q - d
            part = (part + d) % q
        u[unsafe_offset=at.volume_res + t] = part
    elif STEP == TAB_VOL_FOLD:
        var q = primes[unsafe_offset=t]
        var part = u[unsafe_offset=at.volume_res + t]
        for b in range(1, a0):  # the blocks
            part = (part + u[unsafe_offset=at.volume_res + b * count + t]) % q
        u[unsafe_offset=at.volume_res + t] = part
    elif STEP == TAB_VOL:
        u[unsafe_offset=at.volume_part] = dcanon0(volume_cell(u.unsafe_offset(at.volume_res), primes, count, dim, a1))
    elif STEP == TAB_GROUP:
        i32[unsafe_offset=at.group + t] = Int32(t)
        for c in range(dim):
            i32[unsafe_offset=at.link + t * dim + c] = Int32(0)
    elif STEP == TAB_LINK:
        for c in range(dim):
            var g = Int(i32[unsafe_offset=at.nbr + t * dim + c])
            if g <= t:
                continue  # none, or the other one tests it
            var place = 0  # of the point of g that t does not hold
            for s in range(dim):
                if _place_of(i32, at.vert, dim, t, i32[unsafe_offset=at.vert + g * dim + s]) < 0:
                    place = s
            if on_plane_cell(i32.unsafe_offset(at.vert), t, Int(i32[unsafe_offset=at.vert + g * dim + place]), dim, n, at.given, pole,
                             mant, shift, powers, width_of_powers, primes, count, a):
                i32[unsafe_offset=at.link + t * dim + c] = Int32(1)
                i32[unsafe_offset=at.link + g * dim + place] = Int32(1)
    elif STEP == TAB_JOIN:
        var mine = i32[unsafe_offset=at.group + t]
        for c in range(dim):
            if i32[unsafe_offset=at.link + t * dim + c] != 0:
                var other = i32[unsafe_offset=at.group + Int(i32[unsafe_offset=at.nbr + t * dim + c])]
                if other != mine:
                    _ = Atomic.min(i32.unsafe_offset(at.group + Int(max(mine, other))), min(mine, other))
                    i32[unsafe_offset=at.word] = Int32(1)
    elif STEP == TAB_FOLLOW:
        # each label the end of its chain (a label never exceeds its place, so the chain descends)
        var x = i32[unsafe_offset=at.group + t]
        while True:
            var next = i32[unsafe_offset=at.group + Int(x)]
            if next == x:
                break
            x = next
        i32[unsafe_offset=at.group + t] = x
    elif STEP == TAB_ROOT:
        i32[unsafe_offset=at.mark + t] = Int32(1) if Int(i32[unsafe_offset=at.group + t]) == t else Int32(0)
    elif STEP == TAB_VERTEX:
        i32[unsafe_offset=at.vertex + t] = i32[unsafe_offset=at.pos + Int(i32[unsafe_offset=at.group + t])]
    elif STEP == TAB_CENTER:
        if i32[unsafe_offset=at.mark + t] != 0:
            _center(t, Int(i32[unsafe_offset=at.pos + t]), at, i32, u, points, a)
    elif STEP == TAB_EDGE_KEY:
        if a1 == 1:
            vals[unsafe_offset=t] = UInt32(t)
        var x = 0
        var y = 0
        var r = _edge_columns(Int(vals[unsafe_offset=t]), dim, x, y)
        keys[unsafe_offset=t] = UInt32(i32[unsafe_offset=at.vert + r * dim + (y if a1 == 1 else x)])
    elif STEP == TAB_EDGE_NEW:
        var x = 0
        var y = 0
        var r = _edge_columns(Int(vals[unsafe_offset=t]), dim, x, y)
        var mine = i32[unsafe_offset=at.vert + r * dim + y]
        var fresh = t == 0 or keys[unsafe_offset=t - 1] != keys[unsafe_offset=t]
        if not fresh:
            r = _edge_columns(Int(vals[unsafe_offset=t - 1]), dim, x, y)
            fresh = i32[unsafe_offset=at.vert + r * dim + y] != mine
        i32[unsafe_offset=at.mark + t] = Int32(1) if fresh else Int32(0)
    elif STEP == TAB_EDGE_PUT:
        var x = 0
        var y = 0
        var r = _edge_columns(Int(vals[unsafe_offset=t]), dim, x, y)
        var g = Int(i32[unsafe_offset=at.pos + t]) + Int(i32[unsafe_offset=at.mark + t]) - 1
        i32[unsafe_offset=at.entry + t] = Int32(r)
        i32[unsafe_offset=at.own + t] = Int32(g)
        if i32[unsafe_offset=at.mark + t] != 0:
            i32[unsafe_offset=at.start + g] = Int32(t)
            i32[unsafe_offset=at.pair + 2 * g] = i32[unsafe_offset=at.vert + r * dim + x]
            i32[unsafe_offset=at.pair + 2 * g + 1] = i32[unsafe_offset=at.vert + r * dim + y]
        if t == a0 - 1:
            i32[unsafe_offset=at.start + g + 1] = Int32(a0)
    elif STEP == TAB_EDGE_LIVE:
        # the subdivision has the edge, and its ridge an extent of d - 1 dimensions, exactly when the normals of the
        # lifted hull's facets around it span d directions: the simplices that hold it, and beyond each side of theirs
        # that holds it and has no simplex across, the facet with the point at infinity
        var begin = Int(i32[unsafe_offset=at.start + t])
        var end = Int(i32[unsafe_offset=at.start + t + 1])
        var p = i32[unsafe_offset=at.pair + 2 * t]
        var q = i32[unsafe_offset=at.pair + 2 * t + 1]
        var need = at.given
        var open = Int32(0)
        for e in range(begin, end):  # the edge's simplices
            var r = Int(i32[unsafe_offset=at.entry + e])
            for c in range(dim):
                var w = i32[unsafe_offset=at.vert + r * dim + c]
                if w != p and w != q and i32[unsafe_offset=at.nbr + r * dim + c] < 0:
                    open = Int32(1)
        i32[unsafe_offset=at.open + t] = open
        var live = False
        for which in range(all):
            var prime = primes[unsafe_offset=which]
            var rank = 0
            for e in range(begin, end):  # the edge's simplices
                var r = Int(i32[unsafe_offset=at.entry + e])
                var f = Int(i32[unsafe_offset=at.facet + r])
                for c in range(-1, dim):
                    var g = f
                    if c >= 0:
                        var w = h[unsafe_offset=f * dim + c]
                        if w == p or w == q or i32[unsafe_offset=at.nbr + r * dim + _place_of(i32, at.vert, dim, r, w)] >= 0:
                            continue
                        g = Int(h[unsafe_offset=at.f * dim + f * dim + c])
                    if rank < need and normal_cell(h, g, dim, n, at.given, pole, mant, shift, powers, width_of_powers,
                                                   which, prime, a, _row_words(a, dim)):
                        rank = rank_cell(_row_words(a, dim), _held_words(a, dim), rank, need,
                                         dim, prime)
                if rank == need:
                    break
            if rank == need:
                live = True
                break
        i32[unsafe_offset=at.live + t] = Int32(1) if live else Int32(0)
    elif STEP == TAB_POINT_LIVE:
        var open = Int32(0)
        for e in range(Int(i32[unsafe_offset=at.ptr + t]), Int(i32[unsafe_offset=at.ptr + t + 1])):  # the point's simplices
            var r = Int(i32[unsafe_offset=at.hold + e])
            for c in range(dim):
                if Int(i32[unsafe_offset=at.vert + r * dim + c]) != t and i32[unsafe_offset=at.nbr + r * dim + c] < 0:
                    open = Int32(1)
        i32[unsafe_offset=at.open + t] = open
        i32[unsafe_offset=at.live + t] = Int32(1)
    elif STEP >= TAB_SELF:
        _more_item[STEP](t, at, a0, a1, width_of_powers, count, i32, u, keys, vals, points, mant, shift, primes, powers,
                         a)
    else:
        _list_item[STEP](t, at, a0, a1, i32, keys, vals)


# ---------------------------------------------------------------- lane w807: the sphere, the halfspaces, the search


@always_inline
def _about[ow: Origin, ou: Origin, //](
    words: Pointer[UInt64, ow], at: Int, u: Pointer[UInt64, ou], center: Int, c: Int, radius: UInt64
) -> UInt64:
    """Coordinate c of the point at words[at ..] from the center u[center ..], in radii."""
    return ddiv(dsub(words[unsafe_offset=at + c], u[unsafe_offset=center + c]), radius)


@always_inline
def orient_cell[
    oi: Origin, ox: Origin, om: Origin, os: Origin, op: Origin, oq: Origin, oa: MutOrigin, od: MutOrigin, //
](
    i32: Pointer[Int32, oi], row: Int, swap_at: Int, swap_to: Int, d: Int, n: Int, slack: UInt64,
    points: Pointer[UInt64, ox], mant: Pointer[Int64, om], shift: Pointer[Int32, os], powers: Pointer[UInt64, op],
    width: Int, primes: Pointer[UInt64, oq], count: Int, a: MutPointer[UInt64, oa], digits: MutPointer[UInt64, od],
) -> Int:
    """The sign (1, 0 or -1) of the d x d determinant of the d + 1 points i32[row .. row + d], the one in place `swap_at`
    replaced by point `swap_to` (-1: none): rows point r less point 0, r = 1 .. d, in the d given coordinates. Exact.

    THE FLOAT TEST FIRST. Each row is the difference of two float64 points (one rounding: off by at most u = 2^-53 of
    itself) and is brought into [1, 2) by a power of two (exact; a positive factor). Elimination with row pivots
    (`det_cell`) then gives the determinant of a matrix that is off by at most 1.01 d^2 2^d u an entry more, the product
    of the pivots adds d roundings, and a cofactor of rows below 2 is at most (d - 1)! 2^(d - 1): the value is wrong by
    less than d^4 d! 4^d 2^-52. `slack` is 64 times that (the caller's, once a call), and a value larger than it has the
    determinant's sign. A row that is all zeros or subnormal, or whose difference left float64's range, and every value
    within the bound go to the whole numbers (`sign_cell`). `a`: d x d words; `digits`: count words."""
    var foot = swap_to if swap_at == 0 else Int(i32[unsafe_offset=row])
    var usable = True
    for r in range(d):
        var w = swap_to if swap_at == r + 1 else Int(i32[unsafe_offset=row + r + 1])
        var top = 0
        for c in range(d):
            var gap = dsub(points[unsafe_offset=w * d + c], points[unsafe_offset=foot * d + c])
            a[unsafe_offset=r * d + c] = gap
            top = max(top, Int((gap >> 52) & UInt64(0x7FF)))
        if top == 0 or top >= 2046:
            usable = False
        var unit = pow2_word(unit_shift(top))
        for c in range(d):
            a[unsafe_offset=r * d + c] = dmul(a[unsafe_offset=r * d + c], unit)
    if usable:
        var det = det_cell(a, d)
        if dgt(dabs(det), slack):
            return -1 if (det >> 63) != 0 else 1
    return sign_cell(i32.unsafe_offset(row), swap_at, swap_to, d, n, mant, shift, powers, width, primes, count, a, digits)


@always_inline
def _more_item[
    oi: MutOrigin, ou: MutOrigin, ok: MutOrigin, ov: MutOrigin, ox: Origin, om: Origin, os: Origin, oq: Origin,
    op: Origin, oa: MutOrigin, //, STEP: Int,
](
    t: Int, at: HullAt, a0: Int, a1: Int, width_of_powers: Int, count: Int, i32: MutPointer[Int32, oi],
    u: MutPointer[UInt64, ou], keys: MutPointer[UInt32, ok], vals: MutPointer[UInt32, ov], points: Pointer[UInt64, ox],
    mant: Pointer[Int64, om], shift: Pointer[Int32, os], primes: Pointer[UInt64, oq], powers: Pointer[UInt64, op],
    a: MutPointer[UInt64, oa],
):
    """The steps of `sphere_answer`, `halfspace_answer` and `search_answer` (the TAB_* words from TAB_SELF on). Every
    float64 number is made by core/d64_words.mojo's operations on its word, in one fixed order."""
    var n = at.n
    var dim = at.dim
    var param = at.extra + dim  # after the center (the interior point)
    var planes = param + PARAM_WORDS  # the sets' planes, then the regions' sizes
    comptime if STEP == TAB_SELF:
        i32[unsafe_offset=at.vertex + t] = Int32(t)
    elif STEP == TAB_SPH_NEAR:
        var near2 = u[unsafe_offset=param + PARAM_NEAR2]
        for x in range(dim):
            for y in range(x + 1, dim):
                var p = Int(i32[unsafe_offset=at.vert + t * dim + x])
                var q = Int(i32[unsafe_offset=at.vert + t * dim + y])
                var square = D64_ZERO
                for c in range(dim):
                    var gap = dsub(points[unsafe_offset=p * dim + c], points[unsafe_offset=q * dim + c])
                    square = dadd(square, dmul(gap, gap))
                if dle(square, near2):
                    i32[unsafe_offset=at.word] = Int32(1)
    elif STEP == TAB_SPH_POINT:
        if a0 == 0:
            if i32[unsafe_offset=at.ptr + t + 1] == i32[unsafe_offset=at.ptr + t]:
                i32[unsafe_offset=at.word] = Int32(1)
        else:
            var square = D64_ZERO
            for c in range(dim):
                var gap = dsub(points[unsafe_offset=t * dim + c], u[unsafe_offset=at.extra + c])
                square = dadd(square, dmul(gap, gap))
            if dge(dabs(dsub(dsqrt(square), u[unsafe_offset=param + PARAM_RADIUS])), u[unsafe_offset=param + PARAM_NEAR]):
                i32[unsafe_offset=at.word] = Int32(1)
    elif STEP == TAB_SPH_VERTEX:
        var radius = u[unsafe_offset=param + PARAM_RADIUS]
        for c in range(dim):
            u[unsafe_offset=at.center + t * dim + c] = dcanon0(dadd(dmul(radius, u[unsafe_offset=at.face + t * (dim + 1) + c]), u[unsafe_offset=at.extra + c]))
    elif STEP == TAB_SPH_RING:
        var begin = Int(i32[unsafe_offset=at.ptr + t])
        var held = Int(i32[unsafe_offset=at.ptr + t + 1]) - begin
        if held == 0:
            return
        # from the point's lowest facet, through that facet's side with its lower other point (the higher one is left)
        var first = Int(i32[unsafe_offset=at.hold + begin])
        var leave = Int32(-1)
        for c in range(dim):
            var w = i32[unsafe_offset=at.vert + first * dim + c]
            if Int(w) != t:
                leave = w
        var last = first
        _ = _walk[True](at, i32, first, Int32(t), Int32(-1), leave, begin, held, last)
    elif STEP == TAB_SPH_AREA:
        var begin = Int(i32[unsafe_offset=at.ptr + t])
        var held = Int(i32[unsafe_offset=at.ptr + t + 1]) - begin
        var radius = u[unsafe_offset=param + PARAM_RADIUS]
        var size = D64_ZERO
        # (the centre is read beside a vertex from the same buffer: the untracked form of the same pointer)
        var centre = u.unsafe_origin_cast[MutUntrackedOrigin]()
        if a0 == 3 and held > 0:
            # the solid angles of the triangles of the point and two neighbouring vertices of its region, in the region's
            # order: |2 atan2(a . (b x c), 1 + a.b + b.c + c.a)| of the three directions (SciPy's calculate_solid_angles)
            var ax = _about(points, t * 3, u, at.extra, 0, radius)
            var ay = _about(points, t * 3, u, at.extra, 1, radius)
            var az = _about(points, t * 3, u, at.extra, 2, radius)
            var before = at.center + 3 * Int(i32[unsafe_offset=at.ring + begin + held - 1])
            var cx = _about(u, before, centre, at.extra, 0, radius)
            var cy = _about(u, before, centre, at.extra, 1, radius)
            var cz = _about(u, before, centre, at.extra, 2, radius)
            var total = D64_ZERO
            for k in range(held):  # the region's vertices
                var here = at.center + 3 * Int(i32[unsafe_offset=at.ring + begin + k])
                var bx = _about(u, here, centre, at.extra, 0, radius)
                var by = _about(u, here, centre, at.extra, 1, radius)
                var bz = _about(u, here, centre, at.extra, 2, radius)
                var det = dadd(
                    dsub(dmul(ax, dsub(dmul(by, cz), dmul(bz, cy))), dmul(ay, dsub(dmul(bx, cz), dmul(bz, cx)))),
                    dmul(az, dsub(dmul(bx, cy), dmul(by, cx))))
                var ab = dadd(dadd(dmul(ax, bx), dmul(ay, by)), dmul(az, bz))
                var bc = dadd(dadd(dmul(bx, cx), dmul(by, cy)), dmul(bz, cz))
                var ca = dadd(dadd(dmul(cx, ax), dmul(cy, ay)), dmul(cz, az))
                var under = dadd(D64_ONE, dadd(dadd(ab, bc), ca))
                total = dadd(total, dabs(dmul(D64_TWO, datan2_words(det, under))))
                cx = bx
                cy = by
                cz = bz
            size = dmul(total, u[unsafe_offset=param + PARAM_RADIUS2])
        elif a0 == 2:
            # half the arc of each of the point's two edges: an edge's arc is the angle of its chord, 2 atan2(chord,
            # sqrt(4 r^2 - chord^2)), or the rest of the circle when the edge's normal points away from its points
            var total = D64_ZERO
            var four = dadd(D64_TWO, D64_TWO)
            for e in range(begin, begin + held):  # the point's edges
                var s = Int(i32[unsafe_offset=at.hold + e])
                var p0 = Int(i32[unsafe_offset=at.vert + 2 * s])
                var p1 = Int(i32[unsafe_offset=at.vert + 2 * s + 1])
                var x0 = dsub(points[unsafe_offset=2 * p0], u[unsafe_offset=at.extra])
                var y0 = dsub(points[unsafe_offset=2 * p0 + 1], u[unsafe_offset=at.extra + 1])
                var gx = dsub(dsub(points[unsafe_offset=2 * p1], u[unsafe_offset=at.extra]), x0)
                var gy = dsub(dsub(points[unsafe_offset=2 * p1 + 1], u[unsafe_offset=at.extra + 1]), y0)
                var chord2 = dadd(dmul(gx, gx), dmul(gy, gy))
                var rest = dsub(dmul(four, u[unsafe_offset=param + PARAM_RADIUS2]), chord2)
                if dlt(rest, D64_ZERO):
                    rest = D64_ZERO
                var theta = dmul(D64_TWO, datan2_words(dsqrt(chord2), dsqrt(rest)))
                var side = dadd(dmul(x0, dsub(u[unsafe_offset=at.center + 2 * s], u[unsafe_offset=at.extra])),
                                dmul(y0, dsub(u[unsafe_offset=at.center + 2 * s + 1], u[unsafe_offset=at.extra + 1])))
                if dlt(side, D64_ZERO):
                    theta = dsub(dadd(D64_PI, D64_PI), theta)
                total = dadd(total, theta)
            size = dmul(radius, dmul(total, D64_HALF))
        u[unsafe_offset=planes + at.f * (dim + 1) + t] = dcanon0(size)
    elif STEP == TAB_HS_ROOT:
        if i32[unsafe_offset=at.mark + t] != 0:
            var g = Int(i32[unsafe_offset=at.pos + t])
            var offset = u[unsafe_offset=at.face + t * (dim + 1) + dim]
            var under = dneg(offset)
            for c in range(dim):
                var part = u[unsafe_offset=at.face + t * (dim + 1) + c]
                u[unsafe_offset=planes + g * (dim + 1) + c] = part
                u[unsafe_offset=at.center + g * dim + c] = dcanon0(dadd(ddiv(part, under), u[unsafe_offset=at.extra + c]))
            u[unsafe_offset=planes + g * (dim + 1) + dim] = offset
    elif STEP == TAB_FL_KEY:
        if a1 == 1:
            vals[unsafe_offset=t] = UInt32(t)
            keys[unsafe_offset=t] = UInt32(i32[unsafe_offset=at.vert + t])
        else:
            keys[unsafe_offset=t] = UInt32(i32[unsafe_offset=at.vertex + Int(vals[unsafe_offset=t]) // dim])
    elif STEP == TAB_FL_NEW:
        var fresh = t == 0 or keys[unsafe_offset=t - 1] != keys[unsafe_offset=t]
        if not fresh:
            fresh = i32[unsafe_offset=at.vert + Int(vals[unsafe_offset=t - 1])] != i32[unsafe_offset=at.vert + Int(vals[unsafe_offset=t])]
        i32[unsafe_offset=at.mark + t] = Int32(1) if fresh else Int32(0)
    elif STEP == TAB_FL_PUT:
        if i32[unsafe_offset=at.mark + t] != 0:
            i32[unsafe_offset=at.item + Int(i32[unsafe_offset=at.pos + t])] = i32[unsafe_offset=at.vert + Int(vals[unsafe_offset=t])]
    elif STEP == TAB_FL_PTR:
        i32[unsafe_offset=at.more + t] = i32[unsafe_offset=at.pos + _below(keys, a0, UInt32(t))]
    else:
        comptime assert STEP == TAB_FIND
        # a straight walk: from simplex 0, through the first side the point is beyond, until none is (the simplex holds
        # it) or the side has no simplex across (the point is outside the hull). A corner's sign is that of the simplex
        # with the point in the corner's place against the simplex's own.
        var d = at.given
        var first = a0 & 0xFFFFFFFF
        var m = a0 >> 32
        var p = first + t
        var slack = UInt64(a1)
        var digits = u.unsafe_offset(at.digit + t * count).unsafe_origin_cast[MutUntrackedOrigin]()
        var found = -2
        var zeros = 0  # bit c: the point is on the plane of the side across from corner c
        var cur = 0
        for _ in range(m + 1):
            var row = at.vert + cur * dim
            var own = orient_cell(i32, row, -1, 0, d, n, slack, points, mant, shift, powers, width_of_powers, primes, count,
                                  a, digits)
            var moved = False
            zeros = 0
            for c in range(dim):
                var s = orient_cell(i32, row, c, p, d, n, slack, points, mant, shift, powers, width_of_powers, primes,
                                    count, a, digits)
                if s == 0:
                    zeros |= 1 << c
                elif s != own:
                    var following = Int(i32[unsafe_offset=at.nbr + cur * dim + c])
                    if following < 0:
                        found = -1
                    else:
                        cur = following
                    moved = True
                    break
            if found == -1:
                break
            if not moved:
                found = cur
                break
        if found == -2:
            # no walk ended (points on one sphere are cut one fixed way, which a straight walk can go round in): every
            # simplex in turn, so the first that holds the point is the lowest
            zeros = 0
            found = -1
            for r in range(m):
                var row = at.vert + r * dim
                var own = orient_cell(i32, row, -1, 0, d, n, slack, points, mant, shift, powers, width_of_powers, primes,
                                      count, a, digits)
                var inside = True
                for c in range(dim):
                    var s = orient_cell(i32, row, c, p, d, n, slack, points, mant, shift, powers, width_of_powers, primes,
                                        count, a, digits)
                    if s != 0 and s != own:
                        inside = False
                        break
                if inside:
                    found = r
                    break
        if found >= 0 and zeros != 0:
            # on a side: every simplex with the corners the point is not across from holds it. The lowest of them, so a
            # point on a shared side has one answer: the rows that hold the first such corner, ascending
            var row = at.vert + found * dim
            var anchor = 0
            for c in range(dim):
                if (zeros >> c) & 1 == 0:
                    anchor = Int(i32[unsafe_offset=row + c])
                    break
            for e in range(Int(i32[unsafe_offset=at.ptr + anchor]), Int(i32[unsafe_offset=at.ptr + anchor + 1])):
                var r = Int(i32[unsafe_offset=at.hold + e])
                if r >= found:
                    break
                var all = True
                for c in range(dim):
                    if (zeros >> c) & 1 == 0 and _place_of(i32, at.vert, dim, r, i32[unsafe_offset=row + c]) < 0:
                        all = False
                if all:
                    found = r
                    break
        i32[unsafe_offset=at.one + p] = Int32(found)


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
        var begin = Int(i32[unsafe_offset=start + t])
        var count = Int(i32[unsafe_offset=start + t + 1]) - begin
        if count == 0 or i32[unsafe_offset=at.live + t] == 0:
            return
        var p = Int32(t) if a0 != 0 else i32[unsafe_offset=at.pair + 2 * t]
        var q = Int32(-1) if a0 != 0 else i32[unsafe_offset=at.pair + 2 * t + 1]
        var first = Int(i32[unsafe_offset=entry + begin])
        var leave = Int32(-1)
        for c in range(dim):
            var w = i32[unsafe_offset=at.vert + first * dim + c]
            if w != p and w != q:
                leave = w
        var last = first
        if not _walk[True](at, i32, first, p, q, leave, begin, count, last):
            var end = last  # an open fan is walked again, back from its end, away from its hull side
            for c in range(dim):
                var w = i32[unsafe_offset=at.vert + end * dim + c]
                if w != p and w != q and i32[unsafe_offset=at.nbr + end * dim + c] >= 0:
                    leave = w
            _ = _walk[True](at, i32, end, p, q, leave, begin, count, last)
    elif STEP == TAB_LIST_KEY:
        if a1 == 1:
            vals[unsafe_offset=t] = UInt32(t)
            keys[unsafe_offset=t] = UInt32(i32[unsafe_offset=at.vertex + Int(i32[unsafe_offset=entry + t])])
        else:
            keys[unsafe_offset=t] = UInt32(i32[unsafe_offset=at.own + Int(vals[unsafe_offset=t])])
    elif STEP == TAB_LIST_PUT:
        i32[unsafe_offset=at.ring + t] = i32[unsafe_offset=at.vertex + Int(i32[unsafe_offset=entry + Int(vals[unsafe_offset=t])])]
    elif STEP == TAB_LIST_HEAD:
        i32[unsafe_offset=at.mark + Int(i32[unsafe_offset=start + t]) + t] = i32[unsafe_offset=at.open + t] if i32[unsafe_offset=at.live + t] != 0 else Int32(0)
    elif STEP == TAB_LIST_NEW:
        var g = Int(i32[unsafe_offset=at.own + t])
        var begin = Int(i32[unsafe_offset=start + g])
        var fresh = i32[unsafe_offset=at.live + g] != 0
        if fresh and t > begin:
            # (equal vertices stand next to each other; around a ring the last can be the first again)
            var v = i32[unsafe_offset=at.ring + t]
            fresh = v != i32[unsafe_offset=at.ring + t - 1] and v != i32[unsafe_offset=at.ring + begin]
        i32[unsafe_offset=at.mark + t + g + 1] = Int32(1) if fresh else Int32(0)
    elif STEP == TAB_HEAD_PUT:
        var slot = Int(i32[unsafe_offset=start + t]) + t
        if i32[unsafe_offset=at.mark + slot] != 0:
            i32[unsafe_offset=at.item + Int(i32[unsafe_offset=at.pos + slot])] = Int32(-1)
    elif STEP == TAB_ITEM_PUT:
        var slot = t + Int(i32[unsafe_offset=at.own + t]) + 1
        if i32[unsafe_offset=at.mark + slot] != 0:
            i32[unsafe_offset=at.item + Int(i32[unsafe_offset=at.pos + slot])] = i32[unsafe_offset=at.ring + t]
    elif STEP == TAB_LIVE_MARK:
        # the lists' beginnings, before the running sum of the lists themselves takes the sums' place
        i32[unsafe_offset=at.begin + t] = i32[unsafe_offset=at.pos + Int(i32[unsafe_offset=start + t]) + t]
        i32[unsafe_offset=at.mark + t] = i32[unsafe_offset=at.live + t]
    else:
        comptime assert STEP == TAB_LIVE_PUT
        if i32[unsafe_offset=at.mark + t] != 0:
            var g = Int(i32[unsafe_offset=at.pos + t])
            i32[unsafe_offset=at.iptr + g] = i32[unsafe_offset=at.begin + t]
            if a0 == 0:
                i32[unsafe_offset=at.pairs + 2 * g] = i32[unsafe_offset=at.pair + 2 * t]
                i32[unsafe_offset=at.pairs + 2 * g + 1] = i32[unsafe_offset=at.pair + 2 * t + 1]


# ---------------------------------------------------------------- the answers


struct HullField[dt: DType](Copyable, Movable):
    """One table of an answer: its `count` words on the host, or, for a call whose arrays lie on the device, the number of
    the device answer that holds them (`kept`, in x_neighbors/lent_out.mojo `GraphLent`; `words` is then empty)."""
    var words: List[Scalar[Self.dt]]
    var count: Int
    var kept: Int

    def __init__(out self):
        self.words = List[Scalar[Self.dt]]()
        self.count = 0
        self.kept = -1

    def __init__(out self, var words: List[Scalar[Self.dt]]):
        self.count = len(words)
        self.words = words^
        self.kept = -1

    def __init__(out self, *, count: Int, kept: Int):
        self.words = List[Scalar[Self.dt]]()
        self.count = count
        self.kept = kept

    def taken(mut self) -> List[Scalar[Self.dt]]:
        """The host words, moved out."""
        var got = List[Scalar[Self.dt]]()
        swap(got, self.words)
        return got^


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

    def ints(mut self, at: Int, count: Int) raises -> HullField[DType.int32]:
        ...

    def numbers(mut self, at: Int, count: Int) raises -> HullField[DType.uint64]:
        """Float64 numbers, as their words."""
        ...

    def set_int(mut self, at: Int, value: Int) raises:
        """One word of the int32 arena, where the tables before it end."""
        ...

    def put(mut self, at: Int, words: List[UInt64]) raises:
        """The call's own float64 numbers, as their words, into the arena of 64-bit words at `at` (lane w807: a
        sphere's center and radius, an interior point). Once a call; `again` leaves them out."""
        ...

    def again(mut self) raises:
        """The hull once more, of the points whose word in `one` is not 0 alone."""
        ...

    def unit(self) -> Int:
        """The power of two of a unit of the points' whole numbers."""
        ...


struct HullAnswer(Movable):
    var vertices: HullField[DType.int32]
    var simplices: HullField[DType.int32]
    var neighbors: HullField[DType.int32]
    var equations: HullField[DType.uint64]  # (float64 numbers here are their words)
    var area: HullField[DType.uint64]
    var volume: HullField[DType.uint64]

    def __init__(out self):
        self.vertices = HullField[DType.int32]()
        self.simplices = HullField[DType.int32]()
        self.neighbors = HullField[DType.int32]()
        self.equations = HullField[DType.uint64]()
        self.area = HullField[DType.uint64]()
        self.volume = HullField[DType.uint64]()


struct DelaunayAnswer(Movable):
    var simplices: HullField[DType.int32]
    var neighbors: HullField[DType.int32]
    var outline: HullField[DType.int32]
    var one: HullField[DType.int32]  # a simplex of each point: the lowest
    var near_ptr: HullField[DType.int32]
    var near: HullField[DType.int32]

    def __init__(out self):
        self.simplices = HullField[DType.int32]()
        self.neighbors = HullField[DType.int32]()
        self.outline = HullField[DType.int32]()
        self.one = HullField[DType.int32]()
        self.near_ptr = HullField[DType.int32]()
        self.near = HullField[DType.int32]()


struct VoronoiAnswer(Movable):
    """The vertices (count x d), the ridges (their two points, and their vertices as lists with -1 for one at infinity) and
    each point's region as such a list."""
    var vertices: HullField[DType.uint64]  # float64 numbers' words
    var ridge_points: HullField[DType.int32]
    var ridge_ptr: HullField[DType.int32]
    var ridges: HullField[DType.int32]
    var region_ptr: HullField[DType.int32]
    var regions: HullField[DType.int32]

    def __init__(out self):
        self.vertices = HullField[DType.uint64]()
        self.ridge_points = HullField[DType.int32]()
        self.ridge_ptr = HullField[DType.int32]()
        self.ridges = HullField[DType.int32]()
        self.region_ptr = HullField[DType.int32]()
        self.regions = HullField[DType.int32]()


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
    """`scipy.spatial.ConvexHull`'s attributes."""
    var corners = 0
    var m = _hull_tables(e, corners)
    var at = e.places()
    var got = HullAnswer()
    got.vertices = e.ints(at.other, corners)
    got.simplices = e.ints(at.vert, m * at.dim)
    got.neighbors = e.ints(at.nbr, m * at.dim)
    got.equations = e.numbers(at.face, m * (at.dim + 1))
    got.area = e.numbers(at.area_part, 1)
    got.volume = e.numbers(at.volume_part, 1)
    return got^


def _hull_tables[E: HullExec](mut e: E, mut corners: Int) raises -> Int:
    """The tables of a hull of corners alone, its planes, area and volume (`hull_answer`'s, and since lane w807
    `halfspace_answer`'s: one sequence of steps, called once by either); the number of facets, and of `corners`. A point
    inside an edge or a face can become a vertex when it is taken before the corners around it. A vertex is a corner
    exactly when the normals of its facets span the space (exact, in every dimension); when one is not, the hull is made
    again of the corners alone."""
    var m = _rows(e, False)
    _holds(e, m)
    e.clear()
    e.run[TAB_CORNER](e.places().n, 0, 0)
    if e.word():
        e.again()
        m = _rows(e, False)
        _holds(e, m)
    var at = e.places()
    corners = m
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
    return m


struct SphereAnswer(Movable):
    """`SphericalVoronoi`: the vertices (facets x dim), each point's facets ascending and (in space) in their order around
    it, and the regions' sizes (2 and 3 dimensions)."""
    var vertices: HullField[DType.uint64]  # float64 numbers' words
    var region_ptr: HullField[DType.int32]
    var regions: HullField[DType.int32]
    var ordered: HullField[DType.int32]
    var areas: HullField[DType.uint64]

    def __init__(out self):
        self.vertices = HullField[DType.uint64]()
        self.region_ptr = HullField[DType.int32]()
        self.regions = HullField[DType.int32]()
        self.ordered = HullField[DType.int32]()
        self.areas = HullField[DType.uint64]()


def sphere_answer[E: HullExec](mut e: E, param: List[UInt64]) raises -> SphereAnswer:
    """`scipy.spatial.SphericalVoronoi` of the hull's points (scipy/spatial/_spherical_voronoi.py): a vertex is the radius
    times a facet's outward normal, from the center; a region the facets that hold its point. `param`: the center, then
    the PARAM_* words. SciPy's two refusals after the rank's, in its order and words: two generators within the threshold
    of each other (here: two points of one facet, the nearest pair of points on a sphere being an edge of their hull, or
    a point that is no corner of the hull, which on a sphere is one given twice), and a radius the points are not at."""
    var at = e.places()
    var dim = at.dim
    var m = _rows(e, False)
    _holds(e, m)
    e.put(at.extra, param)
    e.clear()
    e.run[TAB_SPH_POINT](at.n, 0, 0)
    e.run[TAB_SPH_NEAR](m, 0, 0)
    if e.word():
        raise Error("ValueError: Duplicate generators present.")
    e.run[TAB_SPH_POINT](at.n, 1, 0)
    if e.word():
        raise Error("ValueError: Radius inconsistent with generators.")
    e.run[TAB_FACE](m, 0, 0)
    e.run[TAB_SPH_VERTEX](m, 0, 0)
    var got = SphereAnswer()
    got.vertices = e.numbers(at.center, m * dim)
    got.regions = e.ints(at.hold, m * dim)
    got.region_ptr = e.ints(at.ptr, at.n + 1)
    if dim == 3:
        e.run[TAB_SELF](m, 0, 0)
        e.run[TAB_SPH_RING](at.n, 0, 0)
        got.ordered = e.ints(at.ring, m * dim)
    if dim == 2 or dim == 3:
        e.run[TAB_SPH_AREA](at.n, dim, 0)
        got.areas = e.numbers(at.extra + dim + PARAM_WORDS + at.f * (dim + 1), at.n)
    return got^


struct HalfspaceAnswer(Movable):
    """`HalfspaceIntersection`: the dual points' hull (its corners, area and volume), its facets in one plane as one (their
    points as lists, their planes) and the point where each one's halfspaces meet."""
    var vertices: HullField[DType.int32]
    var area: HullField[DType.uint64]  # float64 numbers' words
    var volume: HullField[DType.uint64]
    var facet_ptr: HullField[DType.int32]
    var facets: HullField[DType.int32]
    var planes: HullField[DType.uint64]  # float64 numbers' words
    var meets: HullField[DType.uint64]

    def __init__(out self):
        self.vertices = HullField[DType.int32]()
        self.area = HullField[DType.uint64]()
        self.volume = HullField[DType.uint64]()
        self.facet_ptr = HullField[DType.int32]()
        self.facets = HullField[DType.int32]()
        self.planes = HullField[DType.uint64]()
        self.meets = HullField[DType.uint64]()


def halfspace_answer[E: HullExec](mut e: E, param: List[UInt64]) raises -> HalfspaceAnswer:
    """`scipy.spatial.HalfspaceIntersection` of the hull of the dual points. Qhull gives a flat face of the dual hull as
    one facet: the triangles of one plane are joined exactly (the steps `voronoi_answer` joins simplices on one sphere
    with), a set numbered by its lowest triangle, the sets in that order. A set's plane is its lowest triangle's, and the
    intersection is interior - normal / offset. `param`: the interior point, then PARAM_WORDS words."""
    var corners = 0
    var m = _hull_tables(e, corners)
    var at = e.places()
    var dim = at.dim
    var got = HalfspaceAnswer()
    got.vertices = e.ints(at.other, corners)
    got.area = e.numbers(at.area_part, 1)
    got.volume = e.numbers(at.volume_part, 1)
    e.put(at.extra, param)
    e.run[TAB_GROUP](m, 0, 0)
    e.run[TAB_LINK](m, 0, 0)
    var joined = True
    while joined:  # driver-loop: until no two linked facets are in different sets
        e.clear()
        e.run[TAB_JOIN](m, 0, 0)
        e.run[TAB_FOLLOW](m, 0, 0)
        joined = e.word()
    e.run[TAB_ROOT](m, 0, 0)
    var sets = e.total(m)
    e.run[TAB_VERTEX](m, 0, 0)
    e.run[TAB_HS_ROOT](m, 0, 0)
    got.planes = e.numbers(at.extra + dim + PARAM_WORDS, sets * (dim + 1))
    got.meets = e.numbers(at.center, sets * dim)
    # each set's points, ascending and once
    var entries = m * dim
    e.run[TAB_FL_KEY](entries, 0, 1)
    e.sort(entries, at.n)
    e.run[TAB_FL_KEY](entries, 0, 0)
    e.sort(entries, max(sets, 1))
    e.run[TAB_FL_NEW](entries, 0, 0)
    var count = e.total(entries)
    e.run[TAB_FL_PUT](entries, 0, 0)
    e.run[TAB_FL_PTR](sets + 1, entries, 0)
    got.facets = e.ints(at.item, count)
    got.facet_ptr = e.ints(at.more, sets + 1)
    return got^


def search_answer[E: HullExec](mut e: E, first: Int, slack: UInt64) raises:
    """`scipy.spatial.tsearch`: for each point from number `first` on (they take no part in the triangulation:
    `HullPoints.take`), the simplex of `delaunay_answer`'s rows that holds it, the lowest when it lies on a side several
    share, -1 outside the hull: the words at `one` + `first`. Every sign is exact (`orient_cell`), so the answer is the
    same on every column."""
    var m = _rows(e, False)
    _holds(e, m)
    e.run[TAB_FIND](e.places().n - first, first + (m << 32), Int(slack))


def delaunay_near[E: HullExec](mut e: E, m: Int) raises -> Int:
    """The points that share one of the m simplices with each point, ascending: how many in all. They stand at `item`, and
    where each point's begin at `iptr`."""
    var at = e.places()
    var pairs = m * at.dim * (at.dim - 1)
    e.run[TAB_PAIR_KEY](pairs, 0, 1)
    e.sort(pairs, at.n)
    e.run[TAB_PAIR_KEY](pairs, 0, 0)
    e.sort(pairs, at.n)
    e.run[TAB_PAIR_NEW](pairs, 0, 0)
    var count = e.total(pairs)
    e.run[TAB_PAIR_PUT](pairs, 0, 0)
    e.run[TAB_PTR](at.n + 1, pairs, 1)
    return count


def delaunay_edges[E: HullExec](mut e: E) raises -> Int:
    """`delaunay_near` of the triangulation, nothing else of it made."""
    return delaunay_near(e, _rows(e, False))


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
    var count = delaunay_near(e, m)
    got.near = e.ints(at.item, count)
    got.near_ptr = e.ints(at.iptr, at.n + 1)
    if at.given == 2:
        e.run[TAB_ORIENT](m, 0, 0)
    got.simplices = e.ints(at.vert, m * at.dim)
    got.neighbors = e.ints(at.nbr, m * at.dim)
    return got^


def _lists[E: HullExec](
    mut e: E, points: Bool, entries: Int, lists: Int, vertices: Int, ordered: Bool, mut ptr: HullField[DType.int32],
    mut items: HullField[DType.int32],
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
    e.set_int(at.iptr + kept, count)  # (the end of the last list: `iptr` has a word more than the most lists)
    ptr = e.ints(at.iptr, kept + 1)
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
