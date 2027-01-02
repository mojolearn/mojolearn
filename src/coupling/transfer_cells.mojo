# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE ITEM OF EVERY STEP OF A TRANSFER BETWEEN MESHES (core/step_run.mojo), over the int32 words and the 64-bit words of one call; coupling/transfer.mojo
issues the steps. Below TR_FIRST they are the sparse constructors' (formats/sparse_make_body.mojo). Every number is a float64 word, so every column has the same.

A CELL is a simplex of d + 1 vertices, d = 1, 2 or 3: intervals, triangles, tetrahedra, in either orientation. `tr_simplex` holds its first vertex o, the inverse G
of its edges' matrix (padded by the identity to 3 x 3) and its determinant; its linear functions at p are (1 - sum w, w) with w = G (p - o).

WHICH CELLS can hold a point or meet a cell: the cells stand in the order of their least x (`TD_ORDER`), and no cell is wider along x than `TD_WIDTH`, so those
in question are one run of that order, found by bisection.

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

#: a linear function this far under 0 is float32's rounding of the points and not a place outside
comptime _INSIDE = 1.0e-6

comptime Four = SIMD[DType.uint64, 4]
comptime Simplex = SIMD[DType.uint64, 16]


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
def tr_simplex(i: StepInt32s, points: Int, cells: Int, d: Int, c: Int) -> Simplex:
    """Lanes 0 .. 2 the first vertex, 3 .. 11 the inverse G of the edges' matrix by rows (row k the gradient of function k + 1), 12 the determinant."""
    var v0 = _at(i, cells + c * (d + 1))
    var m = Simplex(0)
    for a in range(3):
        for k in range(3):
            var v = _at(i, cells + c * (d + 1) + k + 1) if k < d else v0
            m[3 * a + k] = _edge(i, points, d, v0, v, a, k)
    var det = _determinant(m)
    var s = Simplex(0)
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
    return s


@always_inline
def tr_functions(s: Simplex, p: Four) -> Four:
    """The cell's linear functions at p, function 0 in lane 0; 0 past the last."""
    var w = Four(0)
    var rest = D64_ONE
    for k in range(3):
        var x = D64_ZERO
        for a in range(3):
            x = dadd(x, dmul(s[3 + 3 * k + a], dsub(p[a], s[a])))
        w[k + 1] = x
        rest = dsub(rest, x)
    w[0] = rest
    return w


@always_inline
def _point(i: StepInt32s, at: Int, d: Int) -> Four:
    var p = Four(0)
    for a in range(d):
        p[a] = f32w(i, at + a)
    return p


@always_inline
def _least(w: Four, d: Int) -> D64:
    var least = w[0]
    for a in range(1, d + 1):
        if dlt(w[a], least):
            least = w[a]
    return least


@always_inline
def _first_from(i: StepInt32s, s: Int, x: D64) -> Int:
    """The first cell in the order of their low ends that can reach the place x along the first axis."""
    var d = _at(i, s + TD_D)
    var low = _at(i, s + TD_LOW)
    var order = _at(i, s + TD_ORDER)
    var bound = dsub(x, dmul(f32w(i, s + TD_WIDTH), dw(1.0 + 1.0e-6)))
    var a = 0
    var b = _at(i, s + TD_CELLS_N)
    while a < b:
        var middle = (a + b) // 2
        if dlt(f32w(i, low + _at(i, order + middle) * d), bound):
            a = middle + 1
        else:
            b = middle
    return a


struct _Found(ImplicitlyCopyable, Movable):
    """The cell a point lies in, or the one it is least outside of, and its functions there."""

    var cell: Int
    var least: D64
    var w: Four

    @always_inline
    def __init__(out self):
        self.cell = -1
        self.least = D64_ZERO
        self.w = Four(0)

    @always_inline
    def offer(mut self, i: StepInt32s, s: Int, d: Int, c: Int, p: Four):
        """Cell c, where the point is less outside of it; of equal ones the least number stays."""
        var w = tr_functions(tr_simplex(i, _at(i, s + TD_POINTS), _at(i, s + TD_CELLS), d, c), p)
        var least = _least(w, d)
        if self.cell < 0 or dgt(least, self.least) or (deq(least, self.least) and c < self.cell):
            self.cell = c
            self.least = least
            self.w = w


@always_inline
def tr_find(i: StepInt32s, s: Int, p: Four) -> _Found:
    var d = _at(i, s + TD_D)
    var low = _at(i, s + TD_LOW)
    var high = _at(i, s + TD_HIGH)
    var order = _at(i, s + TD_ORDER)
    var count = _at(i, s + TD_CELLS_N)
    var found = _Found()
    # two rounds: the run of cells that can hold it, by their boxes; and, for a point in none of them, all
    var near = True
    while True:
        var k = _first_from(i, s, p[0]) if near else 0
        while k < count:
            var c = _at(i, order + k) if near else k
            k += 1
            if near:
                if dgt(f32w(i, low + c * d), p[0]):
                    break
                var holds = True
                for a in range(d):
                    holds = holds and not dgt(f32w(i, low + c * d + a), p[a]) and not dlt(f32w(i, high + c * d + a), p[a])
                if not holds:
                    continue
            found.offer(i, s, d, c, p)
        if not near or (found.cell >= 0 and not dlt(found.least, dw(-_INSIDE))):
            return found
        near = False


@always_inline
def _shares(w: Four, d: Int, mut sum: D64) -> Four:
    """The functions with those under 0 cut, over their sum: the weights."""
    var held = Four(0)
    sum = D64_ZERO
    for a in range(d + 1):
        held[a] = dmax(w[a], D64_ZERO)
        sum = dadd(sum, held[a])
    for a in range(d + 1):
        held[a] = ddiv(held[a], sum)
    return held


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
    var t_cell = tr_simplex(i, _at(i, s + TD_TO), _at(i, s + TD_TO_CELLS), d, target)
    var s_cell = tr_simplex(i, _at(i, s + TD_POINTS), _at(i, s + TD_CELLS), d, source)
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
                var p = Four(u.load(work + 3 * k), u.load(work + 3 * k + 1), u.load(work + 3 * k + 2), 0)
                var x = tr_functions(t_cell, p)[cuts]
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
        var m = Simplex(0)
        for a in range(3):
            for k in range(3):
                if k < d:
                    m[3 * a + k] = dsub(u.load(work + 3 * (k + 1) + a), u.load(work + a))
                if a >= d or k >= d:
                    m[3 * a + k] = D64_ONE if a == k else D64_ZERO
        var volume = ddiv(dabs(_determinant(m)), dmul(_volume_part(d), dfrom_int((d + 1) * (d + 2))))
        var f_at = work + 16
        var g_at = f_at + 16
        var f_sum = Four(0)
        var g_sum = Four(0)
        for k in range(nv):
            var p = Four(u.load(work + 3 * k), u.load(work + 3 * k + 1), u.load(work + 3 * k + 2), 0)
            var f = tr_functions(t_cell, p)
            var g = tr_functions(s_cell, p)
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
            if deq(tr_simplex(i, q.a1, q.a2, d, t)[12], D64_ZERO):
                i.raise_to(_at(i, s + TD_BAD) + TB_FLAT, Int32(1))
            if q.a5 >= 0:
                # float32 numbers in the order of whole ones: the bits above 2^31, or for a number under 0 their distance below it
                var bits = _at(i, q.a3 + t * d)
                u.store(q.a5 + t, sort_key((1 << 31) + bits if bits >= 0 else (1 << 31) - (bits & 0x7FFFFFFF)))
                var wide = pk_s(bitcast[DType.float32](i.load(q.a4 + t * d)), bitcast[DType.float32](i.load(q.a3 + t * d)))
                i.raise_to(q.a6, bitcast[DType.int32](wide))  # (not under 0, so its bits rise with it)
        elif STEP == TR_LOCATE:
            var d = _at(i, s + TD_D)
            var found = tr_find(i, s, _point(i, _at(i, s + TD_TO) + t * d, d))
            if dlt(found.least, dw(-_INSIDE)):
                i.raise_to(_at(i, s + TD_BAD) + TB_OUTSIDE, Int32(1))
            i.store(q.a1 + t, Int32(found.cell))
            var sum = D64_ZERO
            var w = _shares(found.w, d, sum)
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
            var k = _first_from(i, s, f32w(i, mine))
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
            var cell = tr_simplex(i, _at(i, s + TD_TO), _at(i, s + TD_TO_CELLS), d, t)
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
            var held = tr_simplex(i, _at(i, s + TD_POINTS), _at(i, s + TD_CELLS), d, cell)
            var w = tr_functions(held, _point(i, _at(i, s + TD_TO) + t * d, d))
            var sum = D64_ZERO
            var shares = _shares(w, d, sum)
            # the gradient in the stored weights, whose order in the row is that of the vertices' numbers
            var given = Four(0)
            var mean = D64_ZERO
            for a in range(nv):
                var place = 0
                for b in range(nv):
                    if _at(i, vertices + b) < _at(i, vertices + a):
                        place += 1
                given[a] = f32w(i, q.a2 + t * nv + place)
                mean = dadd(mean, dmul(given[a], shares[a]))
            for a in range(nv):  # through the cut and the sum
                given[a] = ddiv(dsub(given[a], mean), sum) if dgt(w[a], D64_ZERO) else D64_ZERO
            for k in range(d):
                var slope = D64_ZERO
                for a in range(1, nv):
                    slope = dadd(slope, dmul(dsub(given[a], given[0]), held[3 + 3 * (a - 1) + k]))
                u.store(q.a3 + t * d + k, slope)
                for b in range(nv):  # a vertex moved by e moves the functions as the point moved by -w_b e does
                    var e = (t * nv + b) * d + k
                    i.store(q.a4 + e, Int32(_at(i, vertices + b) * d + k))
                    i.store(q.a5 + e, Int32(0))
                    u.store(q.a6 + e, dneg(dmul(w[b], slope)))
        elif STEP == TR_DENSE:
            var first = _at(i, q.a1 + t)
            u.store(q.a3 + t, u.load(q.a2 + first) if _at(i, q.a1 + t + 1) > first else D64_ZERO)
