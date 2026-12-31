# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FULL MATCHING OF LEAST WEIGHT IN A BIPARTITE GRAPH (`scipy.sparse.csgraph.min_weight_full_bipartite_matching`; lane
w781, 2026-12-23: it replaces the search on a dense rows x columns table of float64 numbers that lane w780 ran on one CPU
thread in every library). The memory is linear in the edges and nodes.

THE METHOD is the Hungarian method in phases, every step parallel over nodes. Call the smaller side S and the larger L. A
price u[i] of each S node and v[j] of each L node keep every edge's slack w - u[i] - v[j] at 0 or above, the matched edges'
at 0, and v at 0 for an L node without a partner. Then
  1. TREES grow from every S node without a partner along the edges of slack 0, a level at a time: an L node joins the tree
     of the lowest S node that reaches it, and brings its partner in. A tree that meets an L node without a partner stops,
     and the way back to its root turns over (the pairs along it change), which adds a pair. The trees share no node, so
     all of them turn over at once. Again until no tree gets anywhere.
  2. The DISTANCES of all L nodes from the S nodes without a partner, by slack, in rounds: each node the least over its
     edges of what the round before left (Bellman and Ford's order). D is the least at an L node without a partner; none at
     all means there is no full matching. The prices of every node nearer than D move by the difference, which makes the
     edges of a shortest way slack 0, so the next trees add a pair.
When every S node has a partner the prices prove the weight least: the sum of the prices is a bound that the matched edges
reach.

NOTHING IS ROUNDED. The weights are taken as float64, and each is a whole number times one power of two, 2^low, the lowest
bit any of them has. They are held as those whole numbers, `K` 64-bit words each, so every sum is exact and the matching is
a least one of the weights given, whatever they are. THE BOUND: let the weights lie below 2^high, and let the smaller side
have s nodes. A price is the weight of a way of at most 2 s + 1 edges, a slack at most three prices, a distance a price
more: all below 8 (2 s + 2) weights together. So `high - low <= 64 K - 5 - ceil(log2(2 s + 2))` keeps every one of them
below 2^(64 K - 2). K is the least of 1, 2 and 34 that holds this (`match_words`): one word serves weights that are
multiples of each other's units within 2^41 at a hundred thousand nodes, two serve 53-bit weights whose sizes differ by up
to 2^52 there, and 34 serve every float64 there is (its bits span 2098).

THE MOST PAIRS (`maximum_bipartite_matching`, `structural_rank`: `csg_most_pairs`) are step 1 alone with every weight 0.

ONE BODY. `match_item[STEP, K]` is an item of a step; the CPU column runs the items over its cores, a GPU column one thread
per item, and one driver (`_drive`) issues the steps with the same decisions. An item writes its own node's words, or takes
an atomic integer minimum, and reads what earlier steps left, so both columns return the same pairs, also where several
matchings have the least weight. (SciPy may return another of those.) No state."""
from std.atomic import Atomic
from std.memory import bitcast
from max.gpu.host import DeviceBuffer, DeviceContext
from core.host_column import host_items
from core.lent_operand import words_up
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.session_context import sequence_ctx
from core.sparse_typed import SparseTriples64, group_stable
from core.transfer import transfer_download_list, transfer_upload_list
from x_neighbors.csgraph_run import (
    CSG_TPB, CSG_LVL_UNSET, _dev_ctx, _dev_scan, _dev_word, _blocks, _gid, _offsets, _I32P,
)
from x_neighbors.csgraph_tools import table_lent_bits
from x_neighbors.lent_out import GraphLent

comptime _U64P = MutPointer[UInt64, MutAnyOrigin]
comptime MATCH_NONE_TEXT = "ValueError: no full matching exists"
#: the words of a weight that hold any float64 (the module note)
comptime MATCH_ALL_WORDS = 34

comptime MATCH_START = 0  # an S node: its price the least of its weights, no partner
comptime MATCH_ROOTS = 1  # an S node: a tree of its own when it has no partner
comptime MATCH_BARE = 2  # an L node: in no tree
comptime MATCH_REACH = 3  # an L node: into the tree of the lowest S node an edge of slack 0 leads from
comptime MATCH_FOLLOW = 4  # an S node: into its partner's tree; a root: whether its tree has stopped
comptime MATCH_TURN = 5  # an S node: the way from its tree's end back to it turned over
comptime MATCH_LEFT = 6  # an S node: whether it has no partner
comptime MATCH_NEAR_S = 7  # an S node: distance 0 without a partner, else far
comptime MATCH_NEAR_L = 8  # an L node: far
comptime MATCH_STEP_L = 9  # an L node: the least over its edges
comptime MATCH_STEP_S = 10  # an S node: its partner's distance
comptime MATCH_PART = 11  # the least distance of MATCH_CHUNK L nodes without a partner
comptime MATCH_FOLD = 12  # one item: D, the least of the parts, in the first; the step word says there is one
comptime MATCH_PRICE_S = 13
comptime MATCH_PRICE_L = 14
comptime MATCH_CHUNK = 1024


# ---------------------------------------------------------------- whole numbers of K words


struct Wide[K: Int](Copyable, Movable):
    """A signed whole number of K 64-bit words, the lowest first (two's complement)."""
    var w: Array[UInt64, Self.K]

    @always_inline
    def __init__(out self):
        self.w = Array[UInt64, Self.K](fill=UInt64(0))

    @staticmethod
    @always_inline
    def far() -> Self:
        """Farther than any node: 2^(64 K - 2) (every other number stays below it: the module note)."""
        var got = Self()
        got.w[Self.K - 1] = UInt64(1) << 62
        return got^

    @always_inline
    def is_far(self) -> Bool:
        return self.w[Self.K - 1] == UInt64(1) << 62

    @always_inline
    def is_zero(self) -> Bool:
        var bits = UInt64(0)
        for k in range(Self.K):
            bits |= self.w[k]
        return bits == 0

    @always_inline
    def plus(self, other: Self) -> Self:
        var got = Self()
        var carry = UInt64(0)
        for k in range(Self.K):
            var s = self.w[k] + other.w[k]
            var t = s + carry
            carry = UInt64(1) if s < other.w[k] or t < s else UInt64(0)
            got.w[k] = t
        return got^

    @always_inline
    def less(self, other: Self) -> Self:
        """self - other."""
        var got = Self()
        var borrow = UInt64(0)
        for k in range(Self.K):
            var s = self.w[k] - other.w[k]
            var t = s - borrow
            borrow = UInt64(1) if self.w[k] < other.w[k] or s < borrow else UInt64(0)
            got.w[k] = t
        return got^

    @always_inline
    def below(self, other: Self) -> Bool:
        """self < other."""
        var flip = UInt64(1) << 63
        var a = self.w[Self.K - 1] ^ flip
        var b = other.w[Self.K - 1] ^ flip
        var k = Self.K - 1
        while a == b and k > 0:
            k -= 1
            a = self.w[k]
            b = other.w[k]
        return a < b


@always_inline
def wide_at[o: MutOrigin, //, K: Int](words: MutPointer[UInt64, o], at: Int) -> Wide[K]:
    """Number `at` of an array."""
    var got = Wide[K]()
    for k in range(K):
        got.w[k] = words.unsafe_load(at * K + k)
    return got^


@always_inline
def wide_put[o: MutOrigin, //, K: Int](words: MutPointer[UInt64, o], at: Int, value: Wide[K]):
    for k in range(K):
        words.unsafe_store(at * K + k, value.w[k])


@always_inline
def match_parts(bits: UInt64, mut exponent: Int) -> UInt64:
    """A float64's size as m 2^exponent, m odd (0 for a 0)."""
    var m = bits & UInt64(0xFFFFFFFFFFFFF)
    var field = Int((bits >> 52) & UInt64(0x7FF))
    if field != 0:
        m |= UInt64(1) << 52
    exponent = max(field, 1) - 1075
    if m == 0:
        return m
    while m & 1 == 0:
        m >>= 1
        exponent += 1
    return m


@always_inline
def match_whole[K: Int](w: Float64, low: Int, negate: Bool) -> Wide[K]:
    """The weight as a multiple of 2^low, exact: `low` is no higher than its lowest bit."""
    return match_whole_bits[K](bitcast[DType.uint64](w), low, negate)


@always_inline
def match_whole_bits[K: Int](bits: UInt64, low: Int, negate: Bool) -> Wide[K]:
    """`match_whole` of a float64 given as its word."""
    var exponent = 0
    var m = match_parts(bits, exponent)
    var got = Wide[K]()
    var word = (exponent - low) // 64
    var shift = UInt64((exponent - low) % 64)
    got.w[word] = m << shift
    if shift != 0 and word + 1 < K:
        got.w[word + 1] = m >> (UInt64(64) - shift)
    if ((bits >> 63) != 0) != negate:
        return Wide[K]().less(got)
    return got^


def match_words(width: Int, s: Int) -> Int:
    """The words of a weight (the module note's bound) for weights that span `width` bits and `s` nodes on the smaller
    side."""
    var nodes = 0
    while (1 << nodes) < 2 * s + 2:
        nodes += 1
    if width <= 59 - nodes:
        return 1
    if width <= 123 - nodes:
        return 2
    return MATCH_ALL_WORDS


# ---------------------------------------------------------------- the arrays


struct MatchAt(Copyable, Movable):
    """Where each array stands in the two arenas of a graph with `s` and `l` nodes and `m` edges. int32: the two sides'
    offsets, the L nodes' S neighbours, the partners, the trees, the step word. Whole numbers: the two sides' weights, the
    prices, the distances and the parts of the least one."""
    var s: Int
    var l: Int
    var m: Int
    var ptr_s: Int
    var ptr_l: Int
    var node: Int
    var mate_s: Int
    var mate_l: Int
    var tree_s: Int
    var tree_l: Int
    var origin: Int
    var found: Int
    var closed: Int
    var word: Int
    var ints: Int
    var weight_s: Int
    var weight_l: Int
    var price_s: Int
    var price_l: Int
    var dist_s: Int
    var dist_l: Int
    var part: Int
    var numbers: Int

    @always_inline
    def __init__(out self, s: Int, l: Int, m: Int):
        self.s = s
        self.l = l
        self.m = m
        self.ptr_s = 0
        self.ptr_l = s + 1
        self.node = self.ptr_l + l + 1
        self.mate_s = self.node + m
        self.mate_l = self.mate_s + s
        self.tree_s = self.mate_l + l
        self.tree_l = self.tree_s + s
        self.origin = self.tree_l + l
        self.found = self.origin + l
        self.closed = self.found + s
        self.word = self.closed + s
        self.ints = self.word + 1
        self.weight_s = 0
        self.weight_l = m
        self.price_s = 2 * m
        self.price_l = self.price_s + s
        self.dist_s = self.price_l + l
        self.dist_l = self.dist_s + s
        self.part = self.dist_l + l
        self.numbers = self.part + (l + MATCH_CHUNK - 1) // MATCH_CHUNK


# ---------------------------------------------------------------- the steps


@always_inline
def match_item[oi: MutOrigin, ol: MutOrigin, //, STEP: Int, K: Int](
    t: Int, at: MatchAt, i32: MutPointer[Int32, oi], big: MutPointer[UInt64, ol]
):
    """Item t of a step (the MATCH_* words above)."""
    comptime if STEP == MATCH_START:
        var least = Wide[K].far()
        for k in range(Int(i32.unsafe_load(at.ptr_s + t)), Int(i32.unsafe_load(at.ptr_s + t + 1))):  # its edges
            var w = wide_at[K](big, at.weight_s + k)
            if w.below(least):
                least = w^
        if least.is_far():
            i32.unsafe_store(at.word, Int32(1))
        wide_put[K](big, at.price_s + t, least)
    elif STEP == MATCH_ROOTS:
        i32.unsafe_store(at.tree_s + t, Int32(t) if i32.unsafe_load(at.mate_s + t) < 0 else Int32(-1))
        i32.unsafe_store(at.found + t, CSG_LVL_UNSET)
        i32.unsafe_store(at.closed + t, Int32(0))
    elif STEP == MATCH_BARE:
        i32.unsafe_store(at.tree_l + t, Int32(-1))
    elif STEP == MATCH_REACH:
        if i32.unsafe_load(at.tree_l + t) >= 0:
            return
        var v = wide_at[K](big, at.price_l + t)
        for k in range(Int(i32.unsafe_load(at.ptr_l + t)), Int(i32.unsafe_load(at.ptr_l + t + 1))):  # its edges
            var i = Int(i32.unsafe_load(at.node + k))
            var root = i32.unsafe_load(at.tree_s + i)
            if root < 0 or i32.unsafe_load(at.closed + Int(root)) != 0:
                continue
            var slack = wide_at[K](big, at.weight_l + k).less(wide_at[K](big, at.price_s + i)).less(v)
            if not slack.is_zero():
                continue
            i32.unsafe_store(at.tree_l + t, root)
            i32.unsafe_store(at.origin + t, Int32(i))
            if i32.unsafe_load(at.mate_l + t) < 0:
                _ = Atomic.min(i32.unsafe_offset(at.found + Int(root)), Int32(t))
            i32.unsafe_store(at.word, Int32(1))
            return
    elif STEP == MATCH_FOLLOW:
        if i32.unsafe_load(at.found + t) != CSG_LVL_UNSET:
            i32.unsafe_store(at.closed + t, Int32(1))
        if i32.unsafe_load(at.tree_s + t) < 0:
            i32.unsafe_store(at.tree_s + t, i32.unsafe_load(at.tree_l + Int(i32.unsafe_load(at.mate_s + t))))
    elif STEP == MATCH_TURN:
        var j = i32.unsafe_load(at.found + t)
        if j == CSG_LVL_UNSET:
            return
        while True:  # the way back (a chain: each step names the next)
            var i = Int(i32.unsafe_load(at.origin + Int(j)))
            var next = i32.unsafe_load(at.mate_s + i)
            i32.unsafe_store(at.mate_s + i, j)
            i32.unsafe_store(at.mate_l + Int(j), Int32(i))
            if i == t:
                break
            j = next
        i32.unsafe_store(at.word, Int32(1))
    elif STEP == MATCH_LEFT:
        if i32.unsafe_load(at.mate_s + t) < 0:
            i32.unsafe_store(at.word, Int32(1))
    elif STEP == MATCH_NEAR_S:
        if i32.unsafe_load(at.mate_s + t) < 0:
            wide_put[K](big, at.dist_s + t, Wide[K]())
        else:
            wide_put[K](big, at.dist_s + t, Wide[K].far())
    elif STEP == MATCH_NEAR_L:
        wide_put[K](big, at.dist_l + t, Wide[K].far())
    elif STEP == MATCH_STEP_L:
        var v = wide_at[K](big, at.price_l + t)
        var least = wide_at[K](big, at.dist_l + t)
        var nearer = False
        for k in range(Int(i32.unsafe_load(at.ptr_l + t)), Int(i32.unsafe_load(at.ptr_l + t + 1))):  # its edges
            var i = Int(i32.unsafe_load(at.node + k))
            var d = wide_at[K](big, at.dist_s + i)
            if d.is_far():
                continue
            var reach = d.plus(wide_at[K](big, at.weight_l + k).less(wide_at[K](big, at.price_s + i)).less(v))
            if reach.below(least):
                least = reach^
                nearer = True
        if nearer:
            wide_put[K](big, at.dist_l + t, least)
            i32.unsafe_store(at.word, Int32(1))
    elif STEP == MATCH_STEP_S:
        var j = i32.unsafe_load(at.mate_s + t)
        if j >= 0:
            wide_put[K](big, at.dist_s + t, wide_at[K](big, at.dist_l + Int(j)))
    elif STEP == MATCH_PART:
        var least = Wide[K].far()
        for j in range(t * MATCH_CHUNK, min(at.l, (t + 1) * MATCH_CHUNK)):  # the part's nodes
            if i32.unsafe_load(at.mate_l + j) < 0:
                var d = wide_at[K](big, at.dist_l + j)
                if d.below(least):
                    least = d^
        wide_put[K](big, at.part + t, least)
    elif STEP == MATCH_FOLD:
        var least = wide_at[K](big, at.part)
        for k in range(at.part + 1, at.numbers):  # the parts
            var d = wide_at[K](big, k)
            if d.below(least):
                least = d^
        if not least.is_far():
            i32.unsafe_store(at.word, Int32(1))
        wide_put[K](big, at.part, least)
    elif STEP == MATCH_PRICE_S:
        var by = wide_at[K](big, at.part)
        var d = wide_at[K](big, at.dist_s + t)
        if d.below(by):
            wide_put[K](big, at.price_s + t, wide_at[K](big, at.price_s + t).plus(by.less(d)))
    else:
        comptime assert STEP == MATCH_PRICE_L
        var by = wide_at[K](big, at.part)
        var d = wide_at[K](big, at.dist_l + t)
        if d.below(by):
            wide_put[K](big, at.price_l + t, wide_at[K](big, at.price_l + t).less(by.less(d)))


def match_kernel[STEP: Int, K: Int](count: Int32, s: Int32, l: Int32, m: Int32, i32: _I32P, big: _U64P):
    var t = _gid()
    if t < Int(count):
        match_item[STEP, K](t, MatchAt(Int(s), Int(l), Int(m)), i32, big)


# ---- a dense graph that lies on the device: its edges, where they lie. S and L are its rows and columns, or `turned` its
# columns and rows; a node's neighbours ascend, as the sorted lists' do.


@always_inline
def _dense_place(t: Int, k: Int, small: Bool, turned: Bool, cols: Int) -> Int:
    """The cell of the edge between node t of the side named and node k of the other."""
    var by_row = small != turned
    return t * cols + k if by_row else k * cols + t


@always_inline
def _dense_edge(x: UInt64) -> Bool:
    return (x & UInt64(0x7FFFFFFFFFFFFFFF)) != 0


def match_dense_count_kernel(
    dense: _U64P, s: Int32, l: Int32, cols: Int32, turned: Int32, small: Int32, weighed: Int32, cnt: _I32P, marks: _I32P
):
    """A node's edges counted. `weighed`: mark 0 for a weight that is no finite number, the lowest bit's exponent of any in
    mark 1 and the negated end of the highest in mark 2 (integer minima)."""
    var t = _gid()
    if t >= Int(s if small != 0 else l):
        return
    var c = Int32(0)
    var low = CSG_LVL_UNSET
    var high = CSG_LVL_UNSET
    for k in range(Int(l if small != 0 else s)):  # the other side's nodes
        var x = dense.unsafe_load(_dense_place(t, k, small != 0, turned != 0, Int(cols)))
        if not _dense_edge(x):
            continue
        c += 1
        if weighed != 0:
            if (x >> 52) & UInt64(0x7FF) == UInt64(0x7FF):  # infinite or a NaN
                marks.unsafe_store(0, Int32(1))
                continue
            var exponent = 0
            var size = match_parts(x, exponent)
            low = min(low, Int32(exponent))
            while size != 0:
                size >>= 1
                exponent += 1
            high = min(high, Int32(-exponent))
    cnt.unsafe_store(t, c)
    if low != CSG_LVL_UNSET:
        _ = Atomic.min(marks.unsafe_offset(1), low)
        _ = Atomic.min(marks.unsafe_offset(2), high)


def match_dense_fill_kernel[K: Int, MOST: Bool](
    dense: _U64P, s: Int32, l: Int32, m: Int32, cols: Int32, turned: Int32, small: Int32, low: Int32, maximize: Int32,
    i32: _I32P, big: _U64P,
):
    """A node's edges written from its offset: their weights (0 already with MOST) and, of the L side, their S nodes."""
    var t = _gid()
    if t >= Int(s if small != 0 else l):
        return
    var at = MatchAt(Int(s), Int(l), Int(m))
    var e = Int(i32.unsafe_load((at.ptr_s if small != 0 else at.ptr_l) + t))
    for k in range(Int(l if small != 0 else s)):  # the other side's nodes
        var x = dense.unsafe_load(_dense_place(t, k, small != 0, turned != 0, Int(cols)))
        if not _dense_edge(x):
            continue
        comptime if not MOST:
            wide_put[K](big, (at.weight_s if small != 0 else at.weight_l) + e, match_whole_bits[K](x, Int(low), maximize != 0))
        if small == 0:
            i32.unsafe_store(at.node + e, Int32(k))
        e += 1


def match_pair_flag_kernel(mates: _I32P, count: Int32, flags: _I32P):
    var t = _gid()
    if t < Int(count):
        flags.unsafe_store(t, Int32(1) if mates.unsafe_load(t) >= 0 else Int32(0))


def match_pair_kernel(mates: _I32P, count: Int32, off: _I32P, rows: _I32P, cols: _I32P):
    """A matched row and its column at the row's place among the matched ones."""
    var t = _gid()
    if t < Int(count) and mates.unsafe_load(t) >= 0:
        var to = Int(off.unsafe_load(t))
        rows.unsafe_store(to, Int32(t))
        cols.unsafe_store(to, mates.unsafe_load(t))


trait MatchExec:
    """Where the steps run."""

    def run[STEP: Int](mut self, count: Int) raises:
        """The step's items 0 .. count - 1."""
        ...

    def clear(mut self) raises:
        """The step word to 0."""
        ...

    def word(mut self) raises -> Bool:
        """Whether a step since `clear` set the step word."""
        ...


struct _MatchHost[K: Int](MatchExec, Movable):
    var at: MatchAt
    var i32: List[Int32]
    var big: List[UInt64]

    def __init__(out self, at: MatchAt, var i32: List[Int32], var big: List[UInt64]):
        self.at = at.copy()
        self.i32 = i32^
        self.big = big^

    def run[STEP: Int](mut self, count: Int) raises:
        var pi = self.i32.unsafe_ptr()
        var pb = self.big.unsafe_ptr()
        var at = self.at.copy()

        def one(t: Int) {imm at, imm pi, imm pb}:
            match_item[STEP, Self.K](t, at, pi, pb)

        comptime edges = STEP == MATCH_START or STEP == MATCH_REACH or STEP == MATCH_STEP_L
        host_items(one, count, Self.K * (count + (at.m if edges else 0) + (at.l if STEP == MATCH_PART else 0)))

    def clear(mut self) raises:
        self.i32[self.at.word] = Int32(0)

    def word(mut self) raises -> Bool:
        return self.i32[self.at.word] != 0


struct _MatchDevice[K: Int](MatchExec, Movable):
    var ctx: DeviceContext
    var at: MatchAt
    var i32: DeviceBuffer[DType.int32]
    var big: DeviceBuffer[DType.uint64]
    var step_word: DeviceBuffer[DType.int32]  # a view of the int32 arena

    def __init__(out self, at: MatchAt, i32: List[Int32], big: List[UInt64]) raises:
        var ctx = _dev_ctx()
        var ints = transfer_upload_list[DType.int32](ctx, i32, at.ints, at.ints)
        self.big = transfer_upload_list[DType.uint64](ctx, big, len(big), len(big))
        self.step_word = ints.create_sub_buffer[DType.int32](at.word, 1)
        self.at = at.copy()
        self.i32 = ints^
        self.ctx = ctx^

    def __init__(out self, ctx: DeviceContext, at: MatchAt, var ints: DeviceBuffer[DType.int32],
                 var big: DeviceBuffer[DType.uint64]) raises:
        """Arenas made on the device."""
        self.step_word = ints.create_sub_buffer[DType.int32](at.word, 1)
        self.big = big^
        self.at = at.copy()
        self.i32 = ints^
        self.ctx = ctx.copy()

    def run[STEP: Int](mut self, count: Int) raises:
        self.ctx.enqueue_function[match_kernel[STEP, Self.K]](
            Int32(count), Int32(self.at.s), Int32(self.at.l), Int32(self.at.m), self.i32.unsafe_ptr(),
            self.big.unsafe_ptr(), grid_dim=_blocks(count), block_dim=CSG_TPB)

    def clear(mut self) raises:
        self.ctx.enqueue_memset(self.step_word, Int32(0))

    def word(mut self) raises -> Bool:
        var got = transfer_download_list[DType.int32](self.ctx, self.step_word, 1)
        return got[0] != 0


@always_inline
def _trees[E: MatchExec](mut e: E, s: Int, l: Int) raises:
    """Trees along the edges of slack 0 until none gets anywhere (the module note, step 1): then no way of such edges leads
    from an S node without a partner to an L node without one, so the pairs are the most those edges allow (Berge)."""
    var turned = True
    while turned:  # driver-loop: trees until none gets anywhere
        e.run[MATCH_ROOTS](s)
        e.run[MATCH_BARE](l)
        var grown = True
        while grown:  # driver-loop: over the trees' levels (one word read per level)
            e.clear()
            e.run[MATCH_REACH](l)
            e.run[MATCH_FOLLOW](s)
            grown = e.word()
        e.clear()
        e.run[MATCH_TURN](s)
        turned = e.word()


def _drive[E: MatchExec, //, MOST: Bool](mut e: E, s: Int, l: Int) raises:
    """The phases (the module note); refused when there is no full matching. `MOST`: every weight and price is 0, so every
    edge has slack 0 and the first trees already give the most pairs (`csg_most_pairs`)."""
    comptime if MOST:
        _trees(e, s, l)
        return
    e.clear()
    e.run[MATCH_START](s)
    if e.word():
        raise Error(MATCH_NONE_TEXT)
    var parts = (l + MATCH_CHUNK - 1) // MATCH_CHUNK
    while True:  # driver-loop: over the phases (each adds a pair at least)
        _trees(e, s, l)
        e.clear()
        e.run[MATCH_LEFT](s)
        if not e.word():
            return
        e.run[MATCH_NEAR_S](s)
        e.run[MATCH_NEAR_L](l)
        var nearer = True
        while nearer:  # driver-loop: over the rounds of the distances (one word read per round)
            e.clear()
            e.run[MATCH_STEP_L](l)
            e.run[MATCH_STEP_S](s)
            nearer = e.word()
        e.clear()
        e.run[MATCH_PART](parts)
        e.run[MATCH_FOLD](1)
        if not e.word():
            raise Error(MATCH_NONE_TEXT)
        e.run[MATCH_PRICE_S](s)
        e.run[MATCH_PRICE_L](l)


# ---------------------------------------------------------------- the graph


struct _Edges(Movable):
    """The edges by row: offsets, each edge's row and column (ascending, different), its weight."""
    var ptr: List[Int32]
    var row: List[Int32]
    var col: List[Int32]
    var val: List[Float64]

    def __init__(out self, nr: Int, nc: Int, given: SparseTriples64) raises:
        """The entries of one place added up in their order (as SciPy's conversion to CSR adds them, in float64); a 0 is no
        edge, an infinite or NaN weight is refused. Over the host's cores, once per call, as every sparse admission is."""
        var nnz = len(given.rows)
        # by column, then by row, both stable: each row's columns ascend and equal places keep their order
        var starts = List[Int32]()
        var by_col = List[Int32]()
        group_stable(nc, nr, given.cols, given.rows, starts, by_col)
        var rows = List[Int32](length=nnz, fill=Int32(0))
        var cols = List[Int32](length=nnz, fill=Int32(0))
        var pr = rows.unsafe_ptr()
        var pc = cols.unsafe_ptr()

        def take(k: Int) {imm given, imm by_col, imm pr, imm pc}:
            var e = Int(by_col[k])
            pr[unsafe_offset=k] = given.rows[e]
            pc[unsafe_offset=k] = given.cols[e]

        host_items(take, nnz, nnz)
        var by_row = List[Int32]()
        group_stable(nr, nc, rows, cols, starts, by_row)
        var sums = List[Float64](length=nnz, fill=0.0)  # at the first entry of each place
        var counts = List[Int32](length=max(nr, 1), fill=Int32(0))
        var ps = sums.unsafe_ptr()
        var pn = counts.unsafe_ptr()

        def add(u: Int) {imm given, imm by_col, imm by_row, imm cols, imm starts, imm ps, imm pn}:
            var k = Int(starts[u])
            var c = Int32(0)
            while k < Int(starts[u + 1]):  # row u
                var first = k
                var total = given.vals[Int(by_col[Int(by_row[k])])]
                k += 1
                while k < Int(starts[u + 1]) and cols[Int(by_row[k])] == cols[Int(by_row[first])]:
                    total += given.vals[Int(by_col[Int(by_row[k])])]
                    k += 1
                if (bitcast[DType.uint64](total) >> 52) & UInt64(0x7FF) == UInt64(0x7FF):  # infinite or NaN
                    pn[unsafe_offset=u] = Int32(-1)
                    return
                ps[unsafe_offset=first] = total
                if total != 0.0:
                    c += 1
            pn[unsafe_offset=u] = c

        host_items(add, nr, nnz + nr)
        for u in range(nr):  # the rows' marks (one compare each)
            if counts[u] < 0:
                raise Error("ValueError: matrix contains invalid numeric entries")
        self.ptr = _offsets(counts, nr)
        var m = Int(self.ptr[nr])
        self.row = List[Int32](length=m, fill=Int32(0))
        self.col = List[Int32](length=m, fill=Int32(0))
        self.val = List[Float64](length=m, fill=0.0)
        var kr = self.row.unsafe_ptr()
        var kc = self.col.unsafe_ptr()
        var kv = self.val.unsafe_ptr()
        ref ptr = self.ptr

        def keep(u: Int) {imm ptr, imm by_row, imm cols, imm starts, imm sums, imm kr, imm kc, imm kv}:
            var at = Int(ptr[u])
            for k in range(Int(starts[u]), Int(starts[u + 1])):  # row u
                if sums[k] != 0.0:
                    kr[unsafe_offset=at] = Int32(u)
                    kc[unsafe_offset=at] = cols[Int(by_row[k])]
                    kv[unsafe_offset=at] = sums[k]
                    at += 1

        host_items(keep, nr, nnz + nr)


def _matched[K: Int, MOST: Bool = False](
    s: Int, l: Int, low: Int, maximize: Bool, small_ptr: List[Int32], small_val: List[Float64], large_ptr: List[Int32],
    large_node: List[Int32], large_val: List[Float64], turned: Bool,
) raises -> List[Int32]:
    """The partner of each row (-1: none), the weights in K words. `turned`: the rows are the larger side."""
    var m = len(small_val)
    var at = MatchAt(s, l, m)
    var i32 = List[Int32](length=at.ints, fill=Int32(-1))
    var big = List[UInt64](length=at.numbers * K, fill=UInt64(0))
    var pi = i32.unsafe_ptr()
    var pb = big.unsafe_ptr()

    def edge(e: Int) {imm at, imm pi, imm pb, imm small_val, imm large_val, imm large_node, imm low, imm maximize}:
        wide_put[K](pb, at.weight_s + e, match_whole[K](small_val[e], low, maximize))
        wide_put[K](pb, at.weight_l + e, match_whole[K](large_val[e], low, maximize))
        pi[unsafe_offset=at.node + e] = large_node[e]

    host_items(edge, m, 4 * m * K)
    for i in range(s + 1):  # the offsets
        i32[at.ptr_s + i] = small_ptr[i]
    for j in range(l + 1):
        i32[at.ptr_l + j] = large_ptr[j]
    var first = at.mate_l if turned else at.mate_s
    var rows = l if turned else s
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var e = _MatchHost[K](at, i32^, big^)
        _drive[MOST](e, s, l)
        var mates = List[Int32](capacity=rows)
        for i in range(rows):  # the pairs
            mates.append(e.i32[first + i])
        return mates^
    else:
        var e = _MatchDevice[K](at, i32, big)
        _drive[MOST](e, s, l)
        var view = e.i32.create_sub_buffer[DType.int32](first, rows)
        var mates = transfer_download_list[DType.int32](e.ctx, view, rows)
        _ = view^
        _ = e^
        return mates^


struct _LentEdges(Movable):
    """The edges of a dense nr x nc matrix that lies on the device (nr nc >= 1): the matrix as float64 words, each side's
    offsets, how many edges, and with `weighed` the three marks of `match_dense_count_kernel`."""
    var ctx: DeviceContext
    var dense: DeviceBuffer[DType.uint64]
    var ptr_s: DeviceBuffer[DType.int32]
    var ptr_l: DeviceBuffer[DType.int32]
    var marks: List[Int32]
    var s: Int
    var l: Int
    var m: Int
    var cols: Int
    var turned: Bool

    def __init__(out self, v: Int, dtype: Int, nr: Int, nc: Int, weighed: Bool) raises:
        sequence_ctx().synchronize()  # the session's queue may still write the matrix
        var ctx = _dev_ctx()
        var s = min(nr, nc)
        var l = max(nr, nc)
        var turned = nr > nc
        var dense = words_up[DType.uint64](ctx, v, nr * nc, table_lent_bits(dtype), 0)
        var cnt_s = ctx.enqueue_create_buffer[DType.int32](s)
        var cnt_l = ctx.enqueue_create_buffer[DType.int32](l)
        var marks = ctx.enqueue_create_buffer[DType.int32](3)
        ctx.enqueue_memset(marks, CSG_LVL_UNSET)
        var tn = Int32(1) if turned else Int32(0)
        var wg = Int32(1) if weighed else Int32(0)
        ctx.enqueue_function[match_dense_count_kernel](
            dense.unsafe_ptr(), Int32(s), Int32(l), Int32(nc), tn, Int32(1), wg, cnt_s.unsafe_ptr(), marks.unsafe_ptr(),
            grid_dim=_blocks(s), block_dim=CSG_TPB)
        ctx.enqueue_function[match_dense_count_kernel](
            dense.unsafe_ptr(), Int32(s), Int32(l), Int32(nc), tn, Int32(0), Int32(0), cnt_l.unsafe_ptr(), marks.unsafe_ptr(),
            grid_dim=_blocks(l), block_dim=CSG_TPB)
        var ptr_s = _dev_scan(ctx, cnt_s, s)
        var ptr_l = _dev_scan(ctx, cnt_l, l)
        var m = _dev_word(ctx, ptr_s, s)
        var found = transfer_download_list[DType.int32](ctx, marks, 3)
        _ = cnt_s^  # read by the scans above, which were waited for
        _ = cnt_l^
        _ = marks^
        self.m = m
        self.marks = found^
        self.dense = dense^
        self.ptr_s = ptr_s^
        self.ptr_l = ptr_l^
        self.s = s
        self.l = l
        self.cols = nc
        self.turned = turned
        self.ctx = ctx^

    def matched[K: Int, MOST: Bool](mut self, low: Int, maximize: Bool) raises -> _MatchDevice[K]:
        """The steps over the edges, the weights in K words, as `_matched` runs them: the partners stand in the arena."""
        var ctx = self.ctx.copy()
        var at = MatchAt(self.s, self.l, self.m)
        var ints = ctx.enqueue_create_buffer[DType.int32](at.ints)
        var big = ctx.enqueue_create_buffer[DType.uint64](at.numbers * K)
        ctx.enqueue_memset(ints, Int32(-1))
        ctx.enqueue_memset(big, UInt64(0))
        ctx.enqueue_copy(dst_buf=ints.create_sub_buffer[DType.int32](at.ptr_s, self.s + 1),
                         src_buf=self.ptr_s.create_sub_buffer[DType.int32](0, self.s + 1))
        ctx.enqueue_copy(dst_buf=ints.create_sub_buffer[DType.int32](at.ptr_l, self.l + 1),
                         src_buf=self.ptr_l.create_sub_buffer[DType.int32](0, self.l + 1))
        for side in range(1 if MOST else 2):  # small-loop(the L side, then S's weights, which are all 0 with MOST)
            var count = self.l if side == 0 else self.s
            ctx.enqueue_function[match_dense_fill_kernel[K, MOST]](
                self.dense.unsafe_ptr(), Int32(self.s), Int32(self.l), Int32(self.m), Int32(self.cols),
                Int32(1) if self.turned else Int32(0), Int32(side), Int32(low),
                Int32(1) if maximize else Int32(0), ints.unsafe_ptr(), big.unsafe_ptr(), grid_dim=_blocks(count),
                block_dim=CSG_TPB)
        var e = _MatchDevice[K](ctx, at, ints^, big^)
        _drive[MOST](e, self.s, self.l)
        return e^

    def keep_pairs[K: Int](self, mut e: _MatchDevice[K], mut stay: GraphLent) raises:
        """The matched rows, ascending, and their columns as the next two answers: min(rows, columns) pairs."""
        var rows = self.l if self.turned else self.s
        var ctx = self.ctx.copy()
        var mates = e.i32.create_sub_buffer[DType.int32](e.at.mate_l if self.turned else e.at.mate_s, rows)
        var flags = ctx.enqueue_create_buffer[DType.int32](rows)
        ctx.enqueue_function[match_pair_flag_kernel](mates.unsafe_ptr(), Int32(rows), flags.unsafe_ptr(),
                                                     grid_dim=_blocks(rows), block_dim=CSG_TPB)
        var off = _dev_scan(ctx, flags, rows)
        var row_ind = ctx.enqueue_create_buffer[DType.int32](self.s)
        var col_ind = ctx.enqueue_create_buffer[DType.int32](self.s)
        ctx.enqueue_function[match_pair_kernel](
            mates.unsafe_ptr(), Int32(rows), off.unsafe_ptr(), row_ind.unsafe_ptr(), col_ind.unsafe_ptr(),
            grid_dim=_blocks(rows), block_dim=CSG_TPB)
        stay.keep_ids(ctx, row_ind, self.s)
        stay.keep_ids(ctx, col_ind, self.s)
        _ = mates^
        _ = flags^
        _ = off^
        _ = row_ind^
        _ = col_ind^


def csg_most_pairs_lent(v: Int, dtype: Int, nr: Int, nc: Int, by_row: Bool, mut stay: GraphLent) raises:
    """`csg_most_pairs` of a dense matrix on the device (nr nc >= 1): per column its row, or `by_row` per row its column, as
    the next answer, -1 without one."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
    else:
        var edges = _LentEdges(v, dtype, nr, nc, False)
        var e = edges.matched[1, True](-1074, False)
        var first = e.at.mate_s if by_row != edges.turned else e.at.mate_l
        var count = nr if by_row else nc
        stay.keep_ids(e.ctx, e.i32.create_sub_buffer[DType.int32](first, count), count)
        _ = e^
        _ = edges^


def csg_pairs_lent(v: Int, dtype: Int, nr: Int, nc: Int) raises -> Int:
    """How many pairs `csg_most_pairs_lent` makes: the structural rank, one word home."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
    else:
        var edges = _LentEdges(v, dtype, nr, nc, False)
        var e = edges.matched[1, True](-1074, False)
        var mates = e.i32.create_sub_buffer[DType.int32](e.at.mate_s, edges.s)
        var flags = e.ctx.enqueue_create_buffer[DType.int32](edges.s)
        e.ctx.enqueue_function[match_pair_flag_kernel](mates.unsafe_ptr(), Int32(edges.s), flags.unsafe_ptr(),
                                                       grid_dim=_blocks(edges.s), block_dim=CSG_TPB)
        var off = _dev_scan(e.ctx, flags, edges.s)
        var pairs = _dev_word(e.ctx, off, edges.s)
        _ = mates^
        _ = flags^
        _ = off^
        _ = e^
        _ = edges^
        return pairs


def csg_full_matching_lent(v: Int, dtype: Int, nr: Int, nc: Int, maximize: Bool, mut stay: GraphLent) raises:
    """`csg_full_matching` of a dense matrix on the device (nr nc >= 1): the pairs' rows, ascending, and columns as the next
    two answers."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
    else:
        var edges = _LentEdges(v, dtype, nr, nc, True)
        if edges.marks[0] == Int32(1):
            raise Error("ValueError: matrix contains invalid numeric entries")
        if edges.m == 0:
            raise Error(MATCH_NONE_TEXT)
        var low = Int(edges.marks[1])
        var words = match_words(-Int(edges.marks[2]) - low, edges.s)
        if words == 1:
            var e = edges.matched[1, False](low, maximize)
            edges.keep_pairs(e, stay)
            _ = e^
        elif words == 2:
            var e = edges.matched[2, False](low, maximize)
            edges.keep_pairs(e, stay)
            _ = e^
        else:
            var e = edges.matched[MATCH_ALL_WORDS, False](low, maximize)
            edges.keep_pairs(e, stay)
            _ = e^
        _ = edges^


def csg_most_pairs(nr: Int, nc: Int, given: SparseTriples64) raises -> List[Int32]:
    """`scipy.sparse.csgraph.maximum_bipartite_matching` of the nr x nc matrix whose entries `given` join their row and
    column, whatever their values: per row its column in a matching of the most pairs, -1 without one."""
    var m = len(given.rows)
    if nr == 0 or nc == 0 or m == 0:
        return List[Int32](length=nr, fill=Int32(-1))
    var turned = nr > nc
    var s = min(nr, nc)
    var l = max(nr, nc)
    # the edges by S node, then by L node, both stable: each L node's S neighbours ascend
    var small_ptr = List[Int32]()
    var by_small = List[Int32]()
    if turned:
        group_stable(nc, nr, given.cols, given.rows, small_ptr, by_small)
    else:
        group_stable(nr, nc, given.rows, given.cols, small_ptr, by_small)
    var small = List[Int32](length=m, fill=Int32(0))
    var large = List[Int32](length=m, fill=Int32(0))
    var ps = small.unsafe_ptr()
    var pl = large.unsafe_ptr()

    def take(k: Int) {imm given, imm by_small, imm turned, imm ps, imm pl}:
        var e = Int(by_small[k])
        ps[unsafe_offset=k] = given.cols[e] if turned else given.rows[e]
        pl[unsafe_offset=k] = given.rows[e] if turned else given.cols[e]

    host_items(take, m, m)
    var large_ptr = List[Int32]()
    var by_large = List[Int32]()
    group_stable(l, s, large, small, large_ptr, by_large)
    var node = List[Int32](length=m, fill=Int32(0))
    var pn = node.unsafe_ptr()

    def turn(k: Int) {imm small, imm by_large, imm pn}:
        pn[unsafe_offset=k] = small[Int(by_large[k])]

    host_items(turn, m, m)
    var zeros = List[Float64](length=m, fill=0.0)
    return _matched[1, True](s, l, -1074, False, small_ptr, zeros, large_ptr, node, zeros, turned)


def csg_full_matching(
    nr: Int, nc: Int, given: SparseTriples64, maximize: Bool, mut rows: List[Int32], mut cols: List[Int32],
) raises:
    """`scipy.sparse.csgraph.min_weight_full_bipartite_matching` (the module note) of the nr x nc matrix of the entries
    `given`: the min(nr, nc) pairs, `rows` ascending."""
    rows = List[Int32]()
    cols = List[Int32]()
    if nr == 0 or nc == 0:
        return
    var edges = _Edges(nr, nc, given)
    var m = len(edges.val)
    if m == 0:
        raise Error(MATCH_NONE_TEXT)
    # the same edges by column
    var col_ptr = List[Int32]()
    var order = List[Int32]()
    group_stable(nc, nr, edges.col, edges.row, col_ptr, order)
    var col_row = List[Int32](length=m, fill=Int32(0))
    var col_val = List[Float64](length=m, fill=0.0)
    var pr = col_row.unsafe_ptr()
    var pv = col_val.unsafe_ptr()

    def turn(k: Int) {imm edges, imm order, imm pr, imm pv}:
        pr[unsafe_offset=k] = edges.row[Int(order[k])]
        pv[unsafe_offset=k] = edges.val[Int(order[k])]

    host_items(turn, m, m)
    # the bits the weights span, a part of the edges per item
    var parts = (m + MATCH_CHUNK - 1) // MATCH_CHUNK
    var lows = List[Int](length=parts, fill=0)
    var highs = List[Int](length=parts, fill=0)
    var pl = lows.unsafe_ptr()
    var ph = highs.unsafe_ptr()

    def span(t: Int) {imm edges, imm pl, imm ph, imm m}:
        var low = 1 << 20
        var high = -(1 << 20)
        for e in range(t * MATCH_CHUNK, min(m, (t + 1) * MATCH_CHUNK)):  # the part's edges
            var exponent = 0
            var size = match_parts(bitcast[DType.uint64](edges.val[e]), exponent)
            low = min(low, exponent)
            while size != 0:
                size >>= 1
                exponent += 1
            high = max(high, exponent)
        pl[unsafe_offset=t] = low
        ph[unsafe_offset=t] = high

    host_items(span, parts, 32 * m)
    var low = lows[0]
    var high = highs[0]
    for t in range(1, parts):  # the parts
        low = min(low, lows[t])
        high = max(high, highs[t])
    var s = min(nr, nc)
    var l = max(nr, nc)
    var words = match_words(high - low, s)
    var mates: List[Int32]
    if nr <= nc:
        if words == 1:
            mates = _matched[1](s, l, low, maximize, edges.ptr, edges.val, col_ptr, col_row, col_val, False)
        elif words == 2:
            mates = _matched[2](s, l, low, maximize, edges.ptr, edges.val, col_ptr, col_row, col_val, False)
        else:
            mates = _matched[MATCH_ALL_WORDS](s, l, low, maximize, edges.ptr, edges.val, col_ptr, col_row, col_val, False)
    elif words == 1:
        mates = _matched[1](s, l, low, maximize, col_ptr, col_val, edges.ptr, edges.col, edges.val, True)
    elif words == 2:
        mates = _matched[2](s, l, low, maximize, col_ptr, col_val, edges.ptr, edges.col, edges.val, True)
    else:
        mates = _matched[MATCH_ALL_WORDS](s, l, low, maximize, col_ptr, col_val, edges.ptr, edges.col, edges.val, True)
    for i in range(nr):  # the pairs, by row
        if mates[i] >= 0:
            rows.append(Int32(i))
            cols.append(mates[i])
