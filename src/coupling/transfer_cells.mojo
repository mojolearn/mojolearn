# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE ITEM OF EVERY STEP OF A TRANSFER BETWEEN MESHES (core/step_run.mojo), over the int32 words and the 64-bit words of one call; coupling/transfer.mojo
issues the steps. Below TR_FIRST they are the sparse constructors' (formats/sparse_make_body.mojo). Every number is a float64 word, so every column has the same.

A CELL is a simplex of d + 1 vertices, d = 1, 2 or 3: intervals, triangles, tetrahedra, in either orientation. `tr_simplex` holds its first vertex o, the inverse G
of its edges' matrix (padded by the identity to 3 x 3) and its determinant; its linear functions at p are (1 - sum w, w) with w = G (p - o).

WHICH CELLS can hold a point or meet a cell: the cells stand in the order of their least x (`TD_ORDER`), and no cell is wider along x than `TD_WIDTH`, so those
in question are one run of that order, found by bisection.

A POINT OUTSIDE EVERY CELL has the field's value at the closest point of the mesh (`tr_near`: of each proper part of a cell, its vertices, edges and faces, the
foot of the perpendicular where that lies in the part, and of those the nearest). The same order bounds the search: it goes outward from the point's place on
both sides, and a side ends where the cells left are farther along x alone than the best one found (`tr_find`).

NO VECTOR LANE is chosen at run time: the small arrays are `Array`s (src/sequence/README.md, the fourth: Apple's linker fails on the other).

THE COMMON PART OF TWO CELLS (`TR_CLIP`): the source cell is cut by the target's d + 1 half spaces (function a >= 0) in turn. What a half space leaves of a
simplex with m vertices inside and q outside has the corners (i, 0), vertex i inside, and (i, j), the cut of the edge from it to vertex j outside: a
product of two simplices, which the monotone paths from (0, 0) to (m - 1, q) cut into simplices, one to three of them. Over each piece that is left the products of
two linear functions are integrated exactly: volume / ((d + 1) (d + 2)) (sum f g + sum f sum g) over its corners.

No launch, no allocation, no state."""
from core.d64_words import D64, D64_ONE, D64_ZERO, dabs, dadd, ddiv, deq, dfrom_int, dge, dgt, dlt, dmax, dmul, dneg, dsub, dw
from core.pinned_scalar import pk_s
from core.step_run import StepBody, StepInts
from core.step_words import StepInt32s, StepUInt64s
from fem.words import f32w
from formats.sparse_make_body import MakeBody, sort_key
from std.memory import bitcast

comptime TR_FIRST = 64
comptime TR_CHECK_NUMBERS = 0  # a1 float32 words at
comptime TR_CHECK_INDEX = 1  # a1 whole numbers at, a2 their bound
comptime TR_BOX = 2  # a1 points, a2 cells, a3 the low ends at, a4 the high ends at, a5 the keys' words at (-1: none), a6 the greatest width's place
comptime TR_LOCATE = 3  # a1 each target's cell at, a2 its weights' words at, a3 the entries' rows at, a4 their columns at
comptime TR_PAIR_COUNT = 4  # a1, a2 the target cells' boxes at, a3 the counts at
comptime TR_PAIR_FILL = 5  # the same, a3 the offsets, a4 the pairs' target cells at, a5 their source cells at
comptime TR_CLIP = 6  # a1, a2 the pairs at, a3 the first, a4 the entries' rows at, a5 their columns at, a6 their words at, a7 room at
comptime TR_MASS = 7  # a1 rows at, a2 columns at, a3 words at
comptime TR_SCALE = 8  # a1 the entries' rows at, a2 their words at, a3 the offsets by row of the masses at a4
comptime TR_PULL = 9  # a1 the targets' cells at, a2 the gradient at, a3 the words of the gradient in the targets at, a4 rows at, a5 columns at, a6 words at
comptime TR_DENSE = 10  # a1 the offsets by row of the words at a2, a3 words at

# ---- the description, int32 words at a0
comptime TD_D = 0
comptime TD_POINTS = 1
comptime TD_CELLS = 2
comptime TD_CELLS_N = 3
comptime TD_TO = 4
comptime TD_TO_CELLS = 5
comptime TD_LOW = 6
comptime TD_HIGH = 7
comptime TD_ORDER = 8
comptime TD_WIDTH = 9
comptime TD_BAD = 10  # the place of the flags
comptime TD_WORDS = 11

comptime TB_NUMBER = 0  # a number that is none
comptime TB_INDEX = 1
comptime TB_FLAT = 2  # a cell of no volume
comptime TB_OUTSIDE = 3
comptime TB_COUNT = 4

# ---- room of one clip: pieces that wait (twelve numbers and how many half spaces have cut them), then work
comptime _PIECE = 13
comptime _WAITING = 10
comptime _WORK = _WAITING * _PIECE
comptime TR_ROOM = _WORK + 12 + 4 + 16 + 16

#: the share of the largest coordinate at hand under which a point's distance from a cell is float32's rounding and no place outside. A coordinate is off by at
#: most 2^-24 of itself, in the point and in the cell's side, along up to three axes: 2 sqrt(3) 2^-24 < 2^-22
comptime _ROUNDING = 2.384185791015625e-07

comptime Four = Array[UInt64, 4]
comptime Simplex = Array[UInt64, 13]


@always_inline
def _at(i: StepInt32s, k: Int) -> Int:
    return Int(i.load(k))


@always_inline
def _edge(i: StepInt32s, points: Int, d: Int, v0: Int, v: Int, a: Int, k: Int) -> D64:
    """Entry (a, k) of a simplex' edges from its first vertex, padded by the identity; v the vertex of edge k."""
    if a < d and k < d:
        return dsub(f32w(i, points + v * d + a), f32w(i, points + v0 * d + a))
    return D64_ONE if a == k else D64_ZERO


@always_inline
def _determinant(m: Simplex) -> D64:
    """Of the 3 x 3 matrix in lanes 0 .. 8, by rows."""
    var det = dmul(m[0], dsub(dmul(m[4], m[8]), dmul(m[5], m[7])))
    det = dsub(det, dmul(m[1], dsub(dmul(m[3], m[8]), dmul(m[5], m[6]))))
    return dadd(det, dmul(m[2], dsub(dmul(m[3], m[7]), dmul(m[4], m[6]))))


@always_inline
def tr_simplex(i: StepInt32s, points: Int, cells: Int, d: Int, c: Int, mut s: Simplex):
    """Words 0 .. 2 the first vertex, 3 .. 11 the inverse G of the edges' matrix by rows (row k the gradient of function k + 1), 12 the determinant."""
    var v0 = _at(i, cells + c * (d + 1))
    var m = Simplex(fill=D64_ZERO)
    for a in range(3):
        for k in range(3):
            var v = _at(i, cells + c * (d + 1) + k + 1) if k < d else v0
            m[3 * a + k] = _edge(i, points, d, v0, v, a, k)
    var det = _determinant(m)
    for a in range(3):
        s[a] = f32w(i, points + v0 * d + a) if a < d else D64_ZERO
    s[12] = det
    for k in range(3):
        for a in range(3):  # (G)_ka = cofactor (a, k) / det
            var a1 = (a + 1) % 3
            var a2 = (a + 2) % 3
            var k1 = (k + 1) % 3
            var k2 = (k + 2) % 3
            s[3 + 3 * k + a] = ddiv(dsub(dmul(m[3 * a1 + k1], m[3 * a2 + k2]), dmul(m[3 * a1 + k2], m[3 * a2 + k1])), det)


@always_inline
def tr_functions(s: Simplex, p: Four, mut w: Four):
    """The cell's linear functions at p, function 0 in word 0; 0 past the last."""
    var rest = D64_ONE
    for k in range(3):
        var x = D64_ZERO
        for a in range(3):
            x = dadd(x, dmul(s[3 + 3 * k + a], dsub(p[a], s[a])))
        w[k + 1] = x
        rest = dsub(rest, x)
    w[0] = rest


@always_inline
def _point(i: StepInt32s, at: Int, d: Int, mut p: Four):
    """A point's coordinates, 0 past the last."""
    for a in range(4):
        p[a] = f32w(i, at + a) if a < d else D64_ZERO


@always_inline
def _least(w: Four, d: Int) -> D64:
    var least = w[0]
    for a in range(1, d + 1):
        if dlt(w[a], least):
            least = w[a]
    return least


@always_inline
def _widest(i: StepInt32s, s: Int) -> D64:
    """A bound of every cell's width along the first axis: the greatest, which float32 has rounded."""
    return dmul(f32w(i, s + TD_WIDTH), dw(1.0 + 1.0e-6))


@always_inline
def _first_from(i: StepInt32s, s: Int, bound: D64) -> Int:
    """The first cell in the order of their low ends along the first axis whose low end is not under `bound`."""
    var d = _at(i, s + TD_D)
    var low = _at(i, s + TD_LOW)
    var order = _at(i, s + TD_ORDER)
    var a = 0
    var b = _at(i, s + TD_CELLS_N)
    while a < b:
        var middle = (a + b) // 2
        if dlt(f32w(i, low + _at(i, order + middle) * d), bound):
            a = middle + 1
        else:
            b = middle
    return a


@always_inline
def _side(i: StepInt32s, points: Int, d: Int, v0: Int, v: Int, a: Int) -> D64:
    """Coordinate a of the point numbered v less that of v0."""
    return dsub(f32w(i, points + v * d + a), f32w(i, points + v0 * d + a))


struct _Face(ImplicitlyCopyable, Movable):
    """A proper part of a cell: one, two or three of its vertices (bits of `mask`) by their places in the cell, -1 where there is none, and the products of
    its edges from the first."""

    var first: Int
    var one: Int
    var two: Int
    var g11: D64
    var g12: D64
    var g22: D64
    var det: D64

    @always_inline
    def __init__(out self, i: StepInt32s, points: Int, vertices: Int, d: Int, mask: Int):
        self.first = -1
        self.one = -1
        self.two = -1
        for k in range(d + 1):
            if ((mask >> k) & 1) == 1:
                if self.first < 0:
                    self.first = k
                elif self.one < 0:
                    self.one = k
                else:
                    self.two = k
        # (a vertex that is not there leaves the identity)
        self.g11 = D64_ONE if self.one < 0 else D64_ZERO
        self.g12 = D64_ZERO
        self.g22 = D64_ONE if self.two < 0 else D64_ZERO
        var v0 = _at(i, vertices + self.first)
        for a in range(d):
            if self.one >= 0:
                var x = _side(i, points, d, v0, _at(i, vertices + self.one), a)
                self.g11 = dadd(self.g11, dmul(x, x))
                if self.two >= 0:
                    var y = _side(i, points, d, v0, _at(i, vertices + self.two), a)
                    self.g12 = dadd(self.g12, dmul(x, y))
                    self.g22 = dadd(self.g22, dmul(y, y))
        self.det = dsub(dmul(self.g11, self.g22), dmul(self.g12, self.g12))

    @always_inline
    def along(self, b1: D64, b2: D64) -> D64:
        """The first number of the solution of the products' system for (b1, b2); `across` the second."""
        return ddiv(dsub(dmul(self.g22, b1), dmul(self.g12, b2)), self.det)

    @always_inline
    def across(self, b1: D64, b2: D64) -> D64:
        return ddiv(dsub(dmul(self.g11, b2), dmul(self.g12, b1)), self.det)

    @always_inline
    def spread(self, i: StepInt32s, points: Int, vertices: Int, d: Int, a: Int, x1: D64, x2: D64) -> D64:
        """Coordinate a of x1 times the first edge and x2 times the second."""
        var v0 = _at(i, vertices + self.first)
        var sum = D64_ZERO
        if self.one >= 0:
            sum = dmul(x1, _side(i, points, d, v0, _at(i, vertices + self.one), a))
        if self.two >= 0:
            sum = dadd(sum, dmul(x2, _side(i, points, d, v0, _at(i, vertices + self.two), a)))
        return sum


struct _Near(ImplicitlyCopyable, Movable):
    """How a point stands to a cell: the square of its distance, 0 inside; the least of the cell's functions there; outside, the part (`_Face`'s mask) in
    which the closest point lies."""

    var far: D64
    var least: D64
    var mask: Int

    @always_inline
    def __init__(out self, far: D64, least: D64, mask: Int):
        self.far = far
        self.least = least
        self.mask = mask


@always_inline
def tr_near(i: StepInt32s, points: Int, cells: Int, d: Int, c: Int, p: Four, mut s: Simplex, mut w: Four) -> _Near:
    """Cell c and the point p: in s the cell (`tr_simplex`), in w the weights of its vertices, which are its functions at p, or outside of it at its closest
    point."""
    tr_simplex(i, points, cells, d, c, s)
    tr_functions(s, p, w)
    var least = _least(w, d)
    if not dlt(least, D64_ZERO):
        return _Near(D64_ZERO, least, 0)
    var vertices = cells + c * (d + 1)
    var best = 0
    var far = D64_ZERO
    for mask in range(1, (1 << (d + 1)) - 1):
        var part = _Face(i, points, vertices, d, mask)
        if not dgt(part.det, D64_ZERO):
            continue
        var v0 = _at(i, vertices + part.first)
        var b1 = D64_ZERO
        var b2 = D64_ZERO
        for a in range(d):
            var x = dsub(p[a], f32w(i, points + v0 * d + a))
            b1 = dadd(b1, dmul(x, part.spread(i, points, vertices, d, a, D64_ONE, D64_ZERO)))
            b2 = dadd(b2, dmul(x, part.spread(i, points, vertices, d, a, D64_ZERO, D64_ONE)))
        var x1 = part.along(b1, b2)
        var x2 = part.across(b1, b2)
        var rest = dsub(dsub(D64_ONE, x1), x2)
        if dlt(rest, D64_ZERO) or dlt(x1, D64_ZERO) or dlt(x2, D64_ZERO):
            continue  # (the foot lies beside the part: a smaller one holds the closest point)
        var size = D64_ZERO
        for a in range(d):
            var x = dsub(dsub(p[a], f32w(i, points + v0 * d + a)), part.spread(i, points, vertices, d, a, x1, x2))
            size = dadd(size, dmul(x, x))
        if best == 0 or dlt(size, far):
            best = mask
            far = size
            for k in range(d + 1):
                w[k] = rest if k == part.first else (x1 if k == part.one else (x2 if k == part.two else D64_ZERO))
    return _Near(far, least, best)


struct _Found(ImplicitlyCopyable, Movable):
    """The cell that holds a point, or the one closest to it, and how the point stands to it."""

    var cell: Int
    var near: _Near

    @always_inline
    def __init__(out self):
        self.cell = -1
        self.near = _Near(D64_ZERO, D64_ZERO, 0)


@always_inline
def _box_far(i: StepInt32s, d: Int, low: Int, high: Int, p: Four) -> D64:
    """The square of a point's distance from the box whose ends stand at low and high."""
    var far = D64_ZERO
    for a in range(d):
        var x = dmax(dmax(dsub(f32w(i, low + a), p[a]), dsub(p[a], f32w(i, high + a))), D64_ZERO)
        far = dadd(far, dmul(x, x))
    return far


@always_inline
def tr_find(i: StepInt32s, s: Int, p: Four) -> _Found:
    """The cell of a point (module note). Of cells at one distance, 0 above all, the one it is most inside of, and of equal ones the least number, so the
    answer does not follow the order of the search."""
    var d = _at(i, s + TD_D)
    var low = _at(i, s + TD_LOW)
    var high = _at(i, s + TD_HIGH)
    var order = _at(i, s + TD_ORDER)
    var count = _at(i, s + TD_CELLS_N)
    var wide = _widest(i, s)
    var found = _Found()
    var held = Simplex(fill=D64_ZERO)
    var w = Four(fill=D64_ZERO)
    var above = _first_from(i, s, p[0])
    var below = above - 1
    while below >= 0 or above < count:
        var under = below >= 0
        var c = _at(i, order + (below if under else above))
        # how far along x every cell left on this side is at least
        var gap = dsub(dsub(p[0], f32w(i, low + c * d)), wide) if under else dsub(f32w(i, low + c * d), p[0])
        if found.cell >= 0 and dgt(gap, D64_ZERO) and dgt(dmul(gap, gap), found.near.far):
            if under:
                below = -1
                continue
            break
        if under:
            below -= 1
        else:
            above += 1
        if found.cell >= 0 and dgt(_box_far(i, d, low + c * d, high + c * d, p), found.near.far):
            continue
        var near = tr_near(i, _at(i, s + TD_POINTS), _at(i, s + TD_CELLS), d, c, p, held, w)
        if (found.cell < 0 or dlt(near.far, found.near.far)
                or (deq(near.far, found.near.far)
                    and (dgt(near.least, found.near.least) or (deq(near.least, found.near.least) and c < found.cell)))):
            found.cell = c
            found.near = near
    return found


@always_inline
def _is_outside(i: StepInt32s, s: Int, d: Int, p: Four, cell: Int, far: D64) -> Bool:
    """Whether the point, the square root of `far` from its cell, is farther from it than float32's rounding of both (`_ROUNDING`)."""
    var reach = D64_ZERO
    for a in range(d):
        reach = dmax(reach, dmax(dabs(p[a]), dmax(dabs(f32w(i, _at(i, s + TD_LOW) + cell * d + a)), dabs(f32w(i, _at(i, s + TD_HIGH) + cell * d + a)))))
    reach = dmul(reach, dw(_ROUNDING))
    return dgt(far, dmul(reach, reach))


@always_inline
def _meets(i: StepInt32s, d: Int, one: Int, one_high: Int, other: Int, other_high: Int) -> Bool:
    """Whether the insides of two boxes meet."""
    for a in range(d):
        if not dlt(f32w(i, one + a), f32w(i, other_high + a)) or not dlt(f32w(i, other + a), f32w(i, one_high + a)):
            return False
    return True


@always_inline
def _volume_part(d: Int) -> D64:
    """d!: a simplex' volume is its determinant over it."""
    return dfrom_int(1 if d == 1 else (2 if d == 2 else 6))


@always_inline
def _corner(u: StepUInt64s, work: Int, d: Int, which: Int, inside: Bool) -> Int:
    """The `which`-th vertex of the piece at work whose value (behind its twelve numbers) is, or is not, at least 0."""
    var left = which
    for k in range(d + 1):
        if dge(u.load(work + 12 + k), D64_ZERO) == inside:
            if left == 0:
                return k
            left -= 1
    return 0


@always_inline
def _clip(i: StepInt32s, u: StepUInt64s, s: Int, target: Int, source: Int, room: Int, to: Int):
    """The (d + 1)^2 integrals of a target function times a source function over the two cells' common part, to the words at `to`."""
    var d = _at(i, s + TD_D)
    var nv = d + 1
    var t_cell = Simplex(fill=D64_ZERO)
    var s_cell = Simplex(fill=D64_ZERO)
    tr_simplex(i, _at(i, s + TD_TO), _at(i, s + TD_TO_CELLS), d, target, t_cell)
    tr_simplex(i, _at(i, s + TD_POINTS), _at(i, s + TD_CELLS), d, source, s_cell)
    var p = Four(fill=D64_ZERO)
    var f = Four(fill=D64_ZERO)
    var g = Four(fill=D64_ZERO)
    for k in range(nv * nv):
        u.store(to + k, D64_ZERO)
    for k in range(nv):
        var v = _at(i, _at(i, s + TD_CELLS) + source * nv + k)
        for a in range(3):
            u.store(room + 3 * k + a, f32w(i, _at(i, s + TD_POINTS) + v * d + a) if a < d else D64_ZERO)
    u.store(room + 12, UInt64(0))
    var work = room + _WORK
    var waiting = 1
    while waiting > 0:
        waiting -= 1
        var at = room + waiting * _PIECE
        var cuts = Int(u.load(at + 12))
        for k in range(3 * nv):
            u.store(work + k, u.load(at + k))
        if cuts <= d:
            # the half space of the target's function `cuts`
            var inside = 0
            for k in range(nv):
                for a in range(3):
                    p[a] = u.load(work + 3 * k + a)
                tr_functions(t_cell, p, f)
                var x = f[cuts]
                u.store(work + 12 + k, x)
                if dge(x, D64_ZERO):
                    inside += 1
            if inside == 0:
                continue
            if inside == nv:
                u.store(at + 12, UInt64(cuts + 1))
                waiting += 1
                continue
            for path in range(1 << d):  # a path's step s goes along the cuts where its bit s is 1, as many as there are vertices outside
                var along = 0
                for b in range(d):
                    along += (path >> b) & 1
                if along != nv - inside:
                    continue
                var piece = room + waiting * _PIECE
                var corner = 0
                var cut = 0
                for k in range(nv):
                    var from_ = _corner(u, work, d, corner, True)
                    var share = D64_ZERO
                    var toward = from_
                    if cut > 0:
                        toward = _corner(u, work, d, cut - 1, False)
                        var here = u.load(work + 12 + from_)
                        share = ddiv(here, dsub(here, u.load(work + 12 + toward)))
                    for a in range(3):
                        var x = u.load(work + 3 * from_ + a)
                        u.store(piece + 3 * k + a, dadd(x, dmul(share, dsub(u.load(work + 3 * toward + a), x))))
                    if k < d:
                        if ((path >> k) & 1) == 1:
                            cut += 1
                        else:
                            corner += 1
                u.store(piece + 12, UInt64(cuts + 1))
                waiting += 1
            continue
        # a piece inside all of them
        var m = Simplex(fill=D64_ZERO)
        for a in range(3):
            for k in range(3):
                if k < d:
                    m[3 * a + k] = dsub(u.load(work + 3 * (k + 1) + a), u.load(work + a))
                if a >= d or k >= d:
                    m[3 * a + k] = D64_ONE if a == k else D64_ZERO
        var volume = ddiv(dabs(_determinant(m)), dmul(_volume_part(d), dfrom_int((d + 1) * (d + 2))))
        var f_at = work + 16
        var g_at = f_at + 16
        var f_sum = Four(fill=D64_ZERO)
        var g_sum = Four(fill=D64_ZERO)
        for k in range(nv):
            for a in range(3):
                p[a] = u.load(work + 3 * k + a)
            tr_functions(t_cell, p, f)
            tr_functions(s_cell, p, g)
            for a in range(nv):
                u.store(f_at + 4 * k + a, f[a])
                u.store(g_at + 4 * k + a, g[a])
                f_sum[a] = dadd(f_sum[a], f[a])
                g_sum[a] = dadd(g_sum[a], g[a])
        for a in range(nv):
            for b in range(nv):
                var x = dmul(f_sum[a], g_sum[b])
                for k in range(nv):
                    x = dadd(x, dmul(u.load(f_at + 4 * k + a), u.load(g_at + 4 * k + b)))
                u.store(to + a * nv + b, dadd(u.load(to + a * nv + b), dmul(volume, x)))


struct TransferBody(StepBody):
    @staticmethod
    @always_inline
    def item[oi: MutOrigin, ou: MutOrigin, //, STEP: Int](
        t: Int, q: StepInts, i: MutPointer[Int32, oi], u: MutPointer[UInt64, ou]
    ):
        """Item t of a step (module note)."""
        comptime if STEP < TR_FIRST:
            MakeBody.item[STEP](t, q, i, u)
        else:
            Self.step[STEP - TR_FIRST](t, q, StepInt32s(i), StepUInt64s(u))

    @staticmethod
    @always_inline
    def step[STEP: Int](t: Int, q: StepInts, i: StepInt32s, u: StepUInt64s):
        var s = q.a0
        comptime if STEP == TR_CHECK_NUMBERS:
            if (_at(i, q.a1 + t) & 0x7F800000) == 0x7F800000:
                i.raise_to(_at(i, s + TD_BAD) + TB_NUMBER, Int32(1))
        elif STEP == TR_CHECK_INDEX:
            var v = _at(i, q.a1 + t)
            if v < 0 or v >= q.a2:
                i.raise_to(_at(i, s + TD_BAD) + TB_INDEX, Int32(1))
                i.store(q.a1 + t, Int32(0))  # (the arena's own copy: the steps queued after this one read it)
        elif STEP == TR_BOX:
            var d = _at(i, s + TD_D)
            for a in range(d):
                var low = bitcast[DType.float32](i.load(q.a1 + _at(i, q.a2 + t * (d + 1)) * d + a))
                var high = low
                for k in range(1, d + 1):
                    var x = bitcast[DType.float32](i.load(q.a1 + _at(i, q.a2 + t * (d + 1) + k) * d + a))
                    if x < low:
                        low = x
                    if x > high:
                        high = x
                i.store(q.a3 + t * d + a, bitcast[DType.int32](low))
                i.store(q.a4 + t * d + a, bitcast[DType.int32](high))
            var cell = Simplex(fill=D64_ZERO)
            tr_simplex(i, q.a1, q.a2, d, t, cell)
            if deq(cell[12], D64_ZERO):
                i.raise_to(_at(i, s + TD_BAD) + TB_FLAT, Int32(1))
            if q.a5 >= 0:
                # float32 numbers in the order of whole ones: the bits above 2^31, or for a number under 0 their distance below it
                var bits = _at(i, q.a3 + t * d)
                u.store(q.a5 + t, sort_key((1 << 31) + bits if bits >= 0 else (1 << 31) - (bits & 0x7FFFFFFF)))
                var wide = pk_s(bitcast[DType.float32](i.load(q.a4 + t * d)), bitcast[DType.float32](i.load(q.a3 + t * d)))
                i.raise_to(q.a6, bitcast[DType.int32](wide))  # (not under 0, so its bits rise with it)
        elif STEP == TR_LOCATE:
            var d = _at(i, s + TD_D)
            var p = Four(fill=D64_ZERO)
            _point(i, _at(i, s + TD_TO) + t * d, d, p)
            var found = tr_find(i, s, p)
            if _is_outside(i, s, d, p, found.cell, found.near.far):
                i.raise_to(_at(i, s + TD_BAD) + TB_OUTSIDE, Int32(1))
            i.store(q.a1 + t, Int32(found.cell))
            var cell = Simplex(fill=D64_ZERO)
            var w = Four(fill=D64_ZERO)
            _ = tr_near(i, _at(i, s + TD_POINTS), _at(i, s + TD_CELLS), d, found.cell, p, cell, w)
            for k in range(d + 1):
                var e = t * (d + 1) + k
                u.store(q.a2 + e, w[k])
                i.store(q.a3 + e, Int32(t))
                i.store(q.a4 + e, i.load(_at(i, s + TD_CELLS) + found.cell * (d + 1) + k))
        elif STEP == TR_PAIR_COUNT or STEP == TR_PAIR_FILL:
            var d = _at(i, s + TD_D)
            var low = _at(i, s + TD_LOW)
            var high = _at(i, s + TD_HIGH)
            var order = _at(i, s + TD_ORDER)
            var mine = q.a1 + t * d
            var mine_high = q.a2 + t * d
            var end = f32w(i, mine_high)
            var found = 0
            var k = _first_from(i, s, dsub(f32w(i, mine), _widest(i, s)))
            while k < _at(i, s + TD_CELLS_N):
                var c = _at(i, order + k)
                k += 1
                if not dlt(f32w(i, low + c * d), end):
                    break
                if not _meets(i, d, mine, mine_high, low + c * d, high + c * d):
                    continue
                comptime if STEP == TR_PAIR_FILL:
                    var place = _at(i, q.a3 + t) + found
                    i.store(q.a4 + place, Int32(t))
                    i.store(q.a5 + place, Int32(c))
                found += 1
            comptime if STEP == TR_PAIR_COUNT:
                i.store(q.a3 + t, Int32(found))
        elif STEP == TR_CLIP:
            var d = _at(i, s + TD_D)
            var nv = d + 1
            var pair = q.a3 + t
            var target = _at(i, q.a1 + pair)
            var source = _at(i, q.a2 + pair)
            var first = pair * nv * nv
            _clip(i, u, s, target, source, q.a7 + t * TR_ROOM, q.a6 + first)
            for a in range(nv):
                for b in range(nv):
                    i.store(q.a4 + first + a * nv + b, i.load(_at(i, s + TD_TO_CELLS) + target * nv + a))
                    i.store(q.a5 + first + a * nv + b, i.load(_at(i, s + TD_CELLS) + source * nv + b))
        elif STEP == TR_MASS:
            var d = _at(i, s + TD_D)
            var cell = Simplex(fill=D64_ZERO)
            tr_simplex(i, _at(i, s + TD_TO), _at(i, s + TD_TO_CELLS), d, t, cell)
            var share = ddiv(dabs(cell[12]), dmul(_volume_part(d), dfrom_int(d + 1)))
            for k in range(d + 1):
                var e = t * (d + 1) + k
                i.store(q.a1 + e, i.load(_at(i, s + TD_TO_CELLS) + e))
                i.store(q.a2 + e, Int32(0))
                u.store(q.a3 + e, share)
        elif STEP == TR_SCALE:
            var row = _at(i, q.a1 + t)
            u.store(q.a2 + t, ddiv(u.load(q.a2 + t), u.load(q.a4 + _at(i, q.a3 + row))))
        elif STEP == TR_PULL:
            var d = _at(i, s + TD_D)
            var nv = d + 1
            var cell = _at(i, q.a1 + t)
            var vertices = _at(i, s + TD_CELLS) + cell * nv
            var points = _at(i, s + TD_POINTS)
            var p = Four(fill=D64_ZERO)
            _point(i, _at(i, s + TD_TO) + t * d, d, p)
            var held = Simplex(fill=D64_ZERO)
            var w = Four(fill=D64_ZERO)
            var near = tr_near(i, points, _at(i, s + TD_CELLS), d, cell, p, held, w)
            # the gradient in the stored weights, whose order in the row is that of the vertices' numbers
            var given = Four(fill=D64_ZERO)
            for a in range(nv):
                var place = 0
                for b in range(nv):
                    if _at(i, vertices + b) < _at(i, vertices + a):
                        place += 1
                given[a] = f32w(i, q.a2 + t * nv + place)
            # outside, the weights x of the closest part solve E'E x = E'(p - o), E its edges from its first vertex o: with c the solution for the gradient in x
            # the slope in p is E c, and as E itself turns under the distance r = p - o - E x, its vertices get r c too. A point that rounding alone puts beside
            # the cell, on a side that two share, has the slopes of a point inside
            var outside = near.mask != 0 and _is_outside(i, s, d, p, cell, near.far)
            var turn = Four(fill=D64_ZERO)
            var part = _Face(i, points, vertices, d, near.mask if outside else 1)
            var c1 = D64_ZERO
            var c2 = D64_ZERO
            if outside:
                var g1 = dsub(given[part.one], given[part.first]) if part.one >= 0 else D64_ZERO
                var g2 = dsub(given[part.two], given[part.first]) if part.two >= 0 else D64_ZERO
                c1 = part.along(g1, g2)
                c2 = part.across(g1, g2)
                turn[part.first] = dneg(dadd(c1, c2))
                if part.one >= 0:
                    turn[part.one] = c1
                if part.two >= 0:
                    turn[part.two] = c2
            for k in range(d):
                var slope = D64_ZERO
                var away = D64_ZERO
                if outside:
                    slope = part.spread(i, points, vertices, d, k, c1, c2)
                    away = p[k]
                    for b in range(nv):
                        away = dsub(away, dmul(w[b], f32w(i, points + _at(i, vertices + b) * d + k)))
                else:
                    for a in range(1, nv):
                        slope = dadd(slope, dmul(dsub(given[a], given[0]), held[3 + 3 * (a - 1) + k]))
                u.store(q.a3 + t * d + k, slope)
                for b in range(nv):  # a vertex moved by e moves the functions as the point moved by -w_b e does
                    var e = (t * nv + b) * d + k
                    i.store(q.a4 + e, Int32(_at(i, vertices + b) * d + k))
                    i.store(q.a5 + e, Int32(0))
                    u.store(q.a6 + e, dsub(dmul(turn[b], away), dmul(w[b], slope)))
        elif STEP == TR_DENSE:
            var first = _at(i, q.a1 + t)
            u.store(q.a3 + t, u.load(q.a2 + first) if _at(i, q.a1 + t + 1) > first else D64_ZERO)
