# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHERE A DENDROGRAM'S LEAVES AND LINKS STAND (lane w842, 2026-12-24): what scipy.cluster.hierarchy's `dendrogram` finds on
one walk over the merges (`_dendrogram_calculate_info`), found by steps whose items are independent. `dendro_item[STEP]` is
one item of one step; the CPU column runs the items over its cores, a GPU column one thread each, and one driver issues the
steps, so both columns make the same words. The heights and places are float64 words (core/d64_words.mojo).

THE TREE. n observations, m = n - 1 merges, nodes 0 .. 2 n - 2; a node is not drawn, a leaf of the drawing (an observation,
or a cluster that truncate_mode closes) or a link. SciPy draws a node's left side, then its right side, then its link.
  * How many leaves stand below a link, and the middle of a link, follow from its two sides (D_CLIMB). A round starts at
    every link whose sides both stood before the round and goes on to the parent while the other side of that one stood
    before it too, so a chain of links takes one round, and a link needs one round more than its sides only where both
    needed equally many: floor(log2 n) rounds are enough for n leaves. An item that would join from the other side finds
    the round's own number, which is not "before", so no two items make one link.
  * A node's first place, the leaves drawn before it, is the sum over its ancestors of the left sides it stands right of;
    how many of those it stands right of says how many links are drawn before it. Both sums take each time the ancestor
    twice as far up (D_JUMP). A level of the tree is such a sum too.
  * The colours follow the links in the order left side, link, right side, in which every link has the place of the gap
    between its sides. SciPy counts a new colour at a link at or above the threshold that comes right after one below it.
    So a link's colour is the count of those before it (D_JUMP again, along the gaps).
CARE: once per call; no allocation inside an item. No state."""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from core.d64_words import D64_HALF, D64_ZERO, dadd, dfrom_int, dge, dgt, dle, dmul, dto_int, dv, dw
from core.host_column import host_items
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.transfer import transfer_download_list, transfer_upload_list
from x_cluster.device_ops import x_cluster_ctx

comptime TRUNCATE_NONE = 0
comptime TRUNCATE_LASTP = 1
comptime TRUNCATE_LEVEL = 2
comptime SORT_NONE = 0
comptime SORT_ASCENDING = 1
comptime SORT_DESCENDING = 2
#: a link's colour when it is not one of the palette's
comptime COLOR_ABOVE = -1

comptime D_MOST = 0  # a word of the next fold: the greatest of FOLD distances (a0 the source, a1 the words of it)
comptime D_LIMIT = 1  # the threshold None stands for: 0.7 of the greatest distance (a0 its place)
comptime D_SIDES = 2  # a merge: its two sides in the order drawn (a0 count_sort, a1 distance_sort)
comptime D_UP = 3  # a node: its parent, 1 (the levels' sum)
comptime D_JUMP = 4  # an item: its two sums, and its pointer twice as far (a0 the table read, a1 the one written)
comptime D_KIND = 5  # a node: not drawn, a leaf or a link (a0 the truncation, a1 p, or the levels' table and p)
comptime D_CLIMB_LEAVES = 6  # a link, a round (a0): the leaves below it and below the links it completes
comptime D_CLIMB_MIDDLE = 7  # the same for the middles
comptime D_BESIDE = 8  # a node: its parent, the leaves of the side left of it, and 1 where there is one
comptime D_LEAF = 9  # a leaf: its place, its middle (a0 the sums' table)
comptime D_GAP = 10  # a link: whether it is at or above the threshold, at its gap (a0 the sums' table)
comptime D_TURN = 11  # a gap: whether SciPy counts a colour there, and the gap before it
comptime D_LINK = 12  # a link: its row of the drawing (a0 the sums' table, a1 the colours' table and the palette's length)

comptime KIND_NONE = Int32(0)
comptime KIND_LEAF = Int32(1)
comptime KIND_LINK = Int32(2)
#: the distances one item of D_MOST compares
comptime FOLD = 64
comptime _SEVEN_TENTHS = dw(0.7)
comptime _I32P = MutPointer[Int32, MutAnyOrigin]
comptime _U64P = MutPointer[UInt64, MutAnyOrigin]
comptime _TPB = 256


struct DendroAt(ImplicitlyCopyable, Movable):
    """The places of the arrays in the int32 arena and in the word arena, for m merges."""
    var m: Int
    var n: Int
    var nodes: Int
    var left: Int
    var right: Int
    var parent: Int
    var kind: Int
    var leaves: Int  # how many below each node
    var done: Int  # the round a node's word was made in, for each of the two climbs
    var tables: Int  # two tables for the nodes and two for the gaps, each three words an item: the pointer, the two sums
    var above: Int  # a gap: 1 at or above the threshold
    var order: Int  # the answer: a leaf's node, a leaf's colour, a link's colour
    var leaf_color: Int
    var color: Int
    var ints: Int
    var limit: Int  # the threshold, after the matrix
    var middle: Int
    var x: Int
    var y: Int
    var folds: Int
    var words: Int

    @always_inline
    def __init__(out self, m: Int):
        self.m = m
        self.n = m + 1
        self.nodes = 2 * m + 1
        self.left = 0
        self.right = m
        self.parent = 2 * m
        self.kind = self.parent + self.nodes
        self.leaves = self.kind + self.nodes
        self.done = self.leaves + self.nodes
        self.tables = self.done + 2 * self.nodes
        self.above = self.tables + 12 * self.nodes
        self.order = self.above + self.n
        self.leaf_color = self.order + self.n
        self.color = self.leaf_color + self.n
        self.ints = self.color + self.n
        self.limit = 4 * m
        self.middle = self.limit + 1
        self.x = self.middle + self.nodes
        self.y = self.x + 4 * m
        self.folds = self.y + 4 * m
        self.words = self.folds + m + 1

    @always_inline
    def table(self, which: Int) -> Int:
        return self.tables + 3 * self.nodes * which


# ---------------------------------------------------------------- the items


@always_inline
def _stood[oi: MutOrigin, //](i32: MutPointer[Int32, oi], done: Int, v: Int, now: Int) -> Bool:
    """Whether node v's word was made before round `now` (a leaf's before all: -1)."""
    var made = Int(i32[done + v])
    return made != 0 and made < now


@always_inline
def _climb[oi: MutOrigin, ou: MutOrigin, //, MIDDLE: Bool](
    t: Int, at: DendroAt, now: Int, i32: MutPointer[Int32, oi], u: MutPointer[UInt64, ou]
):
    var done = at.done + (at.nodes if MIDDLE else 0)
    var v = at.n + t
    if i32[at.kind + v] != KIND_LINK or i32[done + v] != 0:
        return
    if not (_stood(i32, done, Int(i32[at.left + t]), now) and _stood(i32, done, Int(i32[at.right + t]), now)):
        return
    while True:  # the links this item completes, from below
        var a = Int(i32[at.left + v - at.n])
        var b = Int(i32[at.right + v - at.n])
        comptime if MIDDLE:
            u[at.middle + v] = dmul(dadd(u[at.middle + a], u[at.middle + b]), D64_HALF)
        else:
            i32[at.leaves + v] = i32[at.leaves + a] + i32[at.leaves + b]
        i32[done + v] = Int32(now)
        var p = Int(i32[at.parent + v])
        if p == v:
            return
        var other = Int(i32[at.left + p - at.n])
        if other == v:
            other = Int(i32[at.right + p - at.n])
        if not _stood(i32, done, other, now):
            return
        v = p


@always_inline
def dendro_item[oi: MutOrigin, ou: MutOrigin, //, STEP: Int](
    t: Int, m: Int, a0: Int, a1: Int, i32: MutPointer[Int32, oi], u: MutPointer[UInt64, ou]
):
    """Item t of a step (the D_* words above). `u` begins with the m x 4 words of Z."""
    var at = DendroAt(m)
    var n = at.n
    var nodes = at.nodes
    comptime if STEP == D_MOST:
        # the first fold reads the distances, every later one the fold before it; the greatest so far from 0 up
        var most = D64_ZERO
        for k in range(FOLD * t, min(FOLD * (t + 1), a1)):
            var v = u[4 * k + 2] if a0 < 0 else u[a0 + k]
            if dgt(v, most):
                most = v
        u[(at.folds if a0 < 0 else a0 + a1) + t] = most
    elif STEP == D_LIMIT:
        u[at.limit] = dmul(u[a0], _SEVEN_TENTHS)
    elif STEP == D_SIDES:
        var a = dto_int(u[4 * t])
        var b = dto_int(u[4 * t + 1])
        var turned = False
        if a0 != SORT_NONE or a1 != SORT_NONE:
            # the observations of each side, or its own distance
            var word = 3 if a0 != SORT_NONE else 2
            var alone = dfrom_int(1 if a0 != SORT_NONE else 0)
            var va = u[4 * (a - n) + word] if a >= n else alone
            var vb = u[4 * (b - n) + word] if b >= n else alone
            turned = dgt(va, vb) == ((a0 if a0 != SORT_NONE else a1) == SORT_ASCENDING)
        i32[at.left + t] = Int32(b if turned else a)
        i32[at.right + t] = Int32(a if turned else b)
        i32[at.parent + a] = Int32(n + t)
        i32[at.parent + b] = Int32(n + t)
        if t == m - 1:
            i32[at.parent + n + t] = Int32(n + t)
    elif STEP == D_UP:
        var p = i32[at.parent + t]
        i32[at.tables + t] = p
        i32[at.tables + nodes + t] = Int32(0 if Int(p) == t else 1)
        i32[at.tables + 2 * nodes + t] = Int32(0)
    elif STEP == D_JUMP:
        var p = Int(i32[a0 + t])
        i32[a1 + t] = i32[a0 + p]
        i32[a1 + nodes + t] = i32[a0 + nodes + t] + i32[a0 + nodes + p]
        i32[a1 + 2 * nodes + t] = i32[a0 + 2 * nodes + t] + i32[a0 + 2 * nodes + p]
    elif STEP == D_KIND:
        var kind = KIND_LINK
        var drawn = True
        if a0 == TRUNCATE_LASTP:  # (a parent is numbered after its sides)
            if t < 2 * n - a1:
                kind = KIND_LEAF
            drawn = t == nodes - 1 or Int(i32[at.parent + t]) >= 2 * n - a1
        elif a0 == TRUNCATE_LEVEL:
            var level = Int(i32[at.table(a1 & 1) + nodes + t])
            if level > a1 >> 1:
                kind = KIND_LEAF
            drawn = level <= (a1 >> 1) + 1
        if t < n:
            kind = KIND_LEAF
        if not drawn:
            kind = KIND_NONE
        i32[at.kind + t] = kind
        i32[at.leaves + t] = Int32(1) if kind == KIND_LEAF else Int32(0)
        i32[at.done + t] = Int32(-1) if kind == KIND_LEAF else Int32(0)
        i32[at.done + nodes + t] = Int32(-1) if kind == KIND_LEAF else Int32(0)
    elif STEP == D_CLIMB_LEAVES:
        _climb[False](t, at, a0, i32, u)
    elif STEP == D_CLIMB_MIDDLE:
        _climb[True](t, at, a0, i32, u)
    elif STEP == D_BESIDE:
        var p = Int(i32[at.parent + t])
        var beside = p != t and Int(i32[at.right + p - n]) == t
        i32[at.tables + t] = Int32(p)
        i32[at.tables + nodes + t] = i32[at.leaves + Int(i32[at.left + p - n])] if beside else Int32(0)
        i32[at.tables + 2 * nodes + t] = Int32(1) if beside else Int32(0)
    elif STEP == D_LEAF:
        if i32[at.kind + t] == KIND_LEAF:
            var place = Int(i32[a0 + nodes + t])
            i32[at.order + place] = Int32(t)
            i32[at.leaf_color + place] = Int32(COLOR_ABOVE)
            u[at.middle + t] = dfrom_int(10 * place + 5)
    elif STEP == D_GAP:
        if i32[at.kind + n + t] == KIND_LINK:
            var gap = Int(i32[a0 + nodes + n + t]) + Int(i32[at.leaves + Int(i32[at.left + t])]) - 1
            var h = u[4 * t + 2]
            var limit = u[at.limit]
            i32[at.above + gap] = Int32(1) if dge(h, limit) or dle(limit, D64_ZERO) else Int32(0)
    elif STEP == D_TURN:
        var counts = t > 0 and i32[at.above + t] != 0 and i32[at.above + t - 1] == 0
        i32[at.table(2) + t] = Int32(t - 1 if t > 0 else 0)
        i32[at.table(2) + nodes + t] = Int32(1) if counts else Int32(0)
        i32[at.table(2) + 2 * nodes + t] = Int32(0)
    else:
        comptime assert STEP == D_LINK
        var v = n + t
        if i32[at.kind + v] != KIND_LINK:
            return
        var a = Int(i32[at.left + t])
        var b = Int(i32[at.right + t])
        var first = Int(i32[a0 + nodes + v])
        var row = first - Int(i32[a0 + 2 * nodes + v]) + Int(i32[at.leaves + v]) - 2
        var gap = first + Int(i32[at.leaves + a]) - 1
        var color = Int32(COLOR_ABOVE)
        if i32[at.above + gap] == 0:
            color = i32[at.table(2 + (a1 & 1)) + nodes + gap] % Int32(a1 >> 1)
        i32[at.color + row] = color
        if i32[at.kind + a] == KIND_LEAF:
            i32[at.leaf_color + first] = color
        if i32[at.kind + b] == KIND_LEAF:
            i32[at.leaf_color + gap + 1] = color
        u[at.x + 4 * row] = u[at.middle + a]
        u[at.x + 4 * row + 1] = u[at.middle + a]
        u[at.x + 4 * row + 2] = u[at.middle + b]
        u[at.x + 4 * row + 3] = u[at.middle + b]
        u[at.y + 4 * row] = u[4 * (a - n) + 2] if i32[at.kind + a] == KIND_LINK else D64_ZERO
        u[at.y + 4 * row + 1] = u[4 * t + 2]
        u[at.y + 4 * row + 2] = u[4 * t + 2]
        u[at.y + 4 * row + 3] = u[4 * (b - n) + 2] if i32[at.kind + b] == KIND_LINK else D64_ZERO


# ---------------------------------------------------------------- where the steps run


def dendro_kernel[STEP: Int](count: Int32, m: Int32, a0: Int64, a1: Int64, i32: _I32P, u: _U64P):
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(count):
        dendro_item[STEP](t, Int(m), Int(a0), Int(a1), i32, u)


trait DendroExec:
    def run[STEP: Int](mut self, count: Int, a0: Int = 0, a1: Int = 0) raises:
        """The step's items 0 .. count - 1."""
        ...

    def ints(mut self, at: Int, count: Int) raises -> List[Int32]:
        ...

    def numbers(mut self, at: Int, count: Int) raises -> List[Float64]:
        ...


def _floats(words: List[UInt64]) -> List[Float64]:
    var made = List[Float64](capacity=len(words))
    for k in range(len(words)):  # small-loop(one word each, once per call)
        made.append(dv(words[k]))
    return made^


def _words(z: List[Float64], threshold: Float64) -> List[UInt64]:
    """The matrix, then the threshold."""
    var made = List[UInt64](capacity=len(z) + 1)
    for k in range(len(z)):  # small-loop(one word each, once per call)
        made.append(dw(z[k]))
    made.append(dw(threshold))
    return made^


struct _DendroHost(DendroExec, Movable):
    var m: Int
    var i32: List[Int32]
    var u: List[UInt64]

    def __init__(out self, z: List[Float64], m: Int, threshold: Float64):
        var at = DendroAt(m)
        self.m = m
        self.i32 = List[Int32](length=at.ints, fill=Int32(0))
        self.u = _words(z, threshold)
        self.u.resize(at.words, UInt64(0))

    def run[STEP: Int](mut self, count: Int, a0: Int = 0, a1: Int = 0) raises:
        var pi = self.i32.unsafe_ptr()
        var pu = self.u.unsafe_ptr()
        var m = self.m

        def one(t: Int) {imm pi, imm pu, imm m, imm a0, imm a1}:
            dendro_item[STEP](t, m, a0, a1, pi, pu)

        host_items(one, count, 8 * count)

    def ints(mut self, at: Int, count: Int) raises -> List[Int32]:
        var got = List[Int32](capacity=count)
        got.extend(Span(self.i32)[at : at + count])
        return got^

    def numbers(mut self, at: Int, count: Int) raises -> List[Float64]:
        var got = List[UInt64](capacity=count)
        got.extend(Span(self.u)[at : at + count])
        return _floats(got)


struct _DendroDevice(DendroExec, Movable):
    var ctx: DeviceContext
    var m: Int
    var i32: DeviceBuffer[DType.int32]
    var u: DeviceBuffer[DType.uint64]

    def __init__(out self, z: List[Float64], m: Int, threshold: Float64) raises:
        var at = DendroAt(m)
        var ctx = x_cluster_ctx()
        self.m = m
        self.i32 = ctx.enqueue_create_buffer[DType.int32](at.ints)
        self.u = transfer_upload_list[DType.uint64](ctx, _words(z, threshold), 4 * m + 1, at.words)
        self.ctx = ctx^

    def run[STEP: Int](mut self, count: Int, a0: Int = 0, a1: Int = 0) raises:
        if count <= 0:
            return
        self.ctx.enqueue_function[dendro_kernel[STEP]](
            Int32(count), Int32(self.m), Int64(a0), Int64(a1), self.i32.unsafe_ptr(), self.u.unsafe_ptr(),
            grid_dim=(count + _TPB - 1) // _TPB, block_dim=_TPB)

    def ints(mut self, at: Int, count: Int) raises -> List[Int32]:
        if count == 0:
            return List[Int32]()
        var view = self.i32.create_sub_buffer[DType.int32](at, count)
        var got = transfer_download_list[DType.int32](self.ctx, view, count)
        _ = view^
        return got^

    def numbers(mut self, at: Int, count: Int) raises -> List[Float64]:
        if count == 0:
            return List[Float64]()
        var view = self.u.create_sub_buffer[DType.uint64](at, count)
        var got = transfer_download_list[DType.uint64](self.ctx, view, count)
        _ = view^
        return _floats(got)


# ---------------------------------------------------------------- the driver


struct Dendrogram(Movable):
    """The plot's data: one row of four x and four y per link, each link's colour (a place in the palette, or
    COLOR_ABOVE), and per leaf its node and its link's colour."""
    var x: List[Float64]
    var y: List[Float64]
    var color: List[Int32]
    var leaves: List[Int32]
    var leaf_color: List[Int32]

    def __init__(out self):
        self.x = List[Float64]()
        self.y = List[Float64]()
        self.color = List[Int32]()
        self.leaves = List[Int32]()
        self.leaf_color = List[Int32]()


def _summed[E: DendroExec](mut e: E, count: Int, first: Int, second: Int) raises -> Int:
    """The sums along the pointers of `count` items from table `first`: 0 when they end in `first`, 1 in `second`."""
    var src = first
    var dst = second
    var reach = 1
    while reach < count:  # driver-loop: over the doublings of a pointer's reach
        e.run[D_JUMP](count, src, dst)
        swap(src, dst)
        reach *= 2
    return 0 if src == first else 1


def _dendrogram_steps[E: DendroExec](
    mut e: E, m: Int, given_p: Int, truncate: Int, has_threshold: Bool, by_count: Int, by_distance: Int, colors: Int
) raises -> Dendrogram:
    var at = DendroAt(m)
    var n = at.n
    if not has_threshold:
        var src = -1
        var count = m
        while src < 0 or count > 1:  # driver-loop: over the folds
            e.run[D_MOST]((count + FOLD - 1) // FOLD, src, count)
            src = at.folds if src < 0 else src + count
            count = (count + FOLD - 1) // FOLD
        e.run[D_LIMIT](1, src)
    e.run[D_SIDES](m, by_count, by_distance)
    var p = given_p
    if truncate == TRUNCATE_LASTP:
        if p > n or p == 0:
            p = n
        e.run[D_KIND](at.nodes, TRUNCATE_LASTP, p)
    elif truncate == TRUNCATE_LEVEL and p > 0:
        e.run[D_UP](at.nodes)
        var which = _summed(e, at.nodes, at.table(0), at.table(1))
        e.run[D_KIND](at.nodes, TRUNCATE_LEVEL, (min(p, at.nodes) << 1) | which)
    else:
        e.run[D_KIND](at.nodes, TRUNCATE_NONE)
    var rounds = 0
    while (2 << rounds) <= n:  # small-loop(log2 of the observations)
        rounds += 1
    for r in range(1, rounds + 1):  # driver-loop: over the rounds (the module note)
        e.run[D_CLIMB_LEAVES](m, r)
    e.run[D_BESIDE](at.nodes)
    var place = at.table(_summed(e, at.nodes, at.table(0), at.table(1)))
    e.run[D_LEAF](at.nodes, place)
    for r in range(1, rounds + 1):  # driver-loop: over the rounds
        e.run[D_CLIMB_MIDDLE](m, r)
    e.run[D_GAP](m, place)
    e.run[D_TURN](m)
    var which = _summed(e, m, at.table(2), at.table(3))
    e.run[D_LINK](m, place, (colors << 1) | which)
    var d = Dendrogram()
    var count = Int(e.ints(at.leaves + at.nodes - 1, 1)[0])
    d.leaves = e.ints(at.order, count)
    d.leaf_color = e.ints(at.leaf_color, count)
    d.color = e.ints(at.color, count - 1)
    d.x = e.numbers(at.x, 4 * (count - 1))
    d.y = e.numbers(at.y, 4 * (count - 1))
    return d^


def dendrogram_of(
    z: List[Float64], m: Int, p: Int, truncate: Int, has_threshold: Bool, threshold: Float64, by_count: Int,
    by_distance: Int, colors: Int
) raises -> Dendrogram:
    """SciPy's `dendrogram` without the drawing, of an admitted linkage matrix of m >= 1 merges. Leaves stand at 5, 15,
    25 ...; the links are in the order SciPy draws them. Links at or above `threshold` (not given: 0.7 of the greatest
    distance) take the colour above; `colors` the palette's length."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var e = _DendroHost(z, m, threshold)
        return _dendrogram_steps(e, m, p, truncate, has_threshold, by_count, by_distance, colors)
    else:
        var e = _DendroDevice(z, m, threshold)
        return _dendrogram_steps(e, m, p, truncate, has_threshold, by_count, by_distance, colors)
