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

WHOLE NUMBERS. The weights are float32. They are held as int64 multiples of one power of two, so every sum is exact and the
proof holds without a tolerance. The largest weight takes `match_bits` bits, few enough that no price or distance can pass
int64 (41 bits for a hundred thousand nodes on the smaller side); a weight whose last bits lie below that unit is rounded to
it (half to even), which never happens while the weights lie within a factor of 2^17 of each other at that size, and more
at smaller ones.

ONE BODY. `match_item[STEP]` is an item of a step; the CPU column runs the items over its cores, a GPU column one thread per
item, and one driver (`_drive`) issues the steps with the same decisions. An item writes its own node's words, or takes an
atomic integer minimum, and reads what earlier steps left, so both columns return the same pairs, also where several
matchings have the least weight. (SciPy may return another of those.) No state."""
from std.atomic import Atomic
from std.memory import bitcast
from max.gpu.host import DeviceBuffer, DeviceContext
from core.host_column import host_items
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.sparse_coo_csr_impl import sparse_csc_to_csr
from core.transfer import transfer_download_list, transfer_upload_list
from x_neighbors.csgraph_run import CSG_TPB, CSG_LVL_UNSET, _dev_ctx, _blocks, _gid, _offsets, _ip, _fp, _I32P, _F32P

comptime _I64P = MutPointer[Int64, MutAnyOrigin]
#: farther than any node (a distance stays below 2^62: `match_bits`)
comptime MATCH_FAR = Int64(1) << 62
comptime MATCH_NONE_TEXT = "ValueError: no full matching exists"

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
comptime MATCH_FOLD = 12  # one item: the least of the parts
comptime MATCH_PRICE_S = 13
comptime MATCH_PRICE_L = 14
comptime MATCH_CHUNK = 1024


# ---------------------------------------------------------------- the words


struct MatchAt(Copyable, Movable):
    """Where each array stands in the two arenas of a graph with `s` and `l` nodes and `m` edges. int32: the L nodes'
    offsets and S neighbours, the partners, the trees; int64: the S nodes' offsets are among the int32 words, their
    weights, the L nodes' weights, the prices, the distances and the parts of the least one."""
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
    var longs: Int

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
        self.longs = self.part + (l + MATCH_CHUNK - 1) // MATCH_CHUNK


def match_bits(s: Int) -> Int:
    """The bits of the largest weight. A price is the weight of a way of at most 2 s + 1 edges, a slack at most three
    prices and a distance a price more, below 8 (2 s + 2) weights together: they stay below 2^62."""
    var bits = 0
    while (1 << bits) < 2 * s + 2:
        bits += 1
    return 59 - bits


@always_inline
def match_whole(w: Float32, top: Int, bits: Int, negate: Bool) -> Int64:
    """The weight as a whole number: float32 word m 2^(e - 150), `top` the largest e, times 2^(bits - 24 + 150 - top),
    rounded half to even. `w` is finite and not 0."""
    var word = bitcast[DType.uint32](w)
    var e = Int((word >> 23) & UInt32(255))
    var m = Int64((word & UInt32(0x7FFFFF)) | UInt32(0x800000))
    var shift = e - top + bits - 24
    if shift >= 0:
        m = m << Int64(shift)
    elif shift < -25:
        m = Int64(0)
    else:
        var down = Int64(-shift)
        var rest = m & ((Int64(1) << down) - 1)
        var half = Int64(1) << (down - 1)
        m = m >> down
        if rest > half or (rest == half and (m & 1) != 0):
            m += 1
    return -m if ((word >> 31) != 0) != negate else m


# ---------------------------------------------------------------- the steps


@always_inline
def match_item[oi: MutOrigin, ol: MutOrigin, //, STEP: Int](
    t: Int, at: MatchAt, i32: MutPointer[Int32, oi], i64: MutPointer[Int64, ol], by: Int64
):
    """Item t of a step (the MATCH_* words above; `by`: D for the prices)."""
    comptime if STEP == MATCH_START:
        var least = MATCH_FAR
        for k in range(Int(i32.unsafe_load(at.ptr_s + t)), Int(i32.unsafe_load(at.ptr_s + t + 1))):  # its edges
            least = min(least, i64.unsafe_load(at.weight_s + k))
        i64.unsafe_store(at.price_s + t, least)
        if least == MATCH_FAR:
            i32.unsafe_store(at.word, Int32(1))
    elif STEP == MATCH_ROOTS:
        i32.unsafe_store(at.tree_s + t, Int32(t) if i32.unsafe_load(at.mate_s + t) < 0 else Int32(-1))
        i32.unsafe_store(at.found + t, CSG_LVL_UNSET)
        i32.unsafe_store(at.closed + t, Int32(0))
    elif STEP == MATCH_BARE:
        i32.unsafe_store(at.tree_l + t, Int32(-1))
    elif STEP == MATCH_REACH:
        if i32.unsafe_load(at.tree_l + t) >= 0:
            return
        var v = i64.unsafe_load(at.price_l + t)
        for k in range(Int(i32.unsafe_load(at.ptr_l + t)), Int(i32.unsafe_load(at.ptr_l + t + 1))):  # its edges
            var i = Int(i32.unsafe_load(at.node + k))
            var root = i32.unsafe_load(at.tree_s + i)
            if root < 0 or i32.unsafe_load(at.closed + Int(root)) != 0:
                continue
            if i64.unsafe_load(at.weight_l + k) - i64.unsafe_load(at.price_s + i) - v != 0:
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
        i64.unsafe_store(at.dist_s + t, Int64(0) if i32.unsafe_load(at.mate_s + t) < 0 else MATCH_FAR)
    elif STEP == MATCH_NEAR_L:
        i64.unsafe_store(at.dist_l + t, MATCH_FAR)
    elif STEP == MATCH_STEP_L:
        var v = i64.unsafe_load(at.price_l + t)
        var old = i64.unsafe_load(at.dist_l + t)
        var least = old
        for k in range(Int(i32.unsafe_load(at.ptr_l + t)), Int(i32.unsafe_load(at.ptr_l + t + 1))):  # its edges
            var i = Int(i32.unsafe_load(at.node + k))
            var d = i64.unsafe_load(at.dist_s + i)
            if d != MATCH_FAR:
                least = min(least, d + (i64.unsafe_load(at.weight_l + k) - i64.unsafe_load(at.price_s + i) - v))
        if least < old:
            i64.unsafe_store(at.dist_l + t, least)
            i32.unsafe_store(at.word, Int32(1))
    elif STEP == MATCH_STEP_S:
        var j = i32.unsafe_load(at.mate_s + t)
        if j >= 0:
            i64.unsafe_store(at.dist_s + t, i64.unsafe_load(at.dist_l + Int(j)))
    elif STEP == MATCH_PART:
        var least = MATCH_FAR
        for j in range(t * MATCH_CHUNK, min(at.l, (t + 1) * MATCH_CHUNK)):  # the part's nodes
            if i32.unsafe_load(at.mate_l + j) < 0:
                least = min(least, i64.unsafe_load(at.dist_l + j))
        i64.unsafe_store(at.part + t, least)
    elif STEP == MATCH_FOLD:
        var least = i64.unsafe_load(at.part)
        for k in range(at.part + 1, at.longs):  # the parts
            least = min(least, i64.unsafe_load(k))
        i64.unsafe_store(at.part, least)
    elif STEP == MATCH_PRICE_S:
        var d = i64.unsafe_load(at.dist_s + t)
        if d < by:
            i64.unsafe_store(at.price_s + t, i64.unsafe_load(at.price_s + t) + (by - d))
    else:
        comptime assert STEP == MATCH_PRICE_L
        var d = i64.unsafe_load(at.dist_l + t)
        if d < by:
            i64.unsafe_store(at.price_l + t, i64.unsafe_load(at.price_l + t) - (by - d))


def match_kernel[STEP: Int](count: Int32, s: Int32, l: Int32, m: Int32, i32: _I32P, i64: _I64P, by: Int64):
    var t = _gid()
    if t < Int(count):
        match_item[STEP](t, MatchAt(Int(s), Int(l), Int(m)), i32, i64, by)


trait MatchExec:
    """Where the steps run."""

    def run[STEP: Int](mut self, count: Int, by: Int64) raises:
        """The step's items 0 .. count - 1."""
        ...

    def clear(mut self) raises:
        """The step word to 0."""
        ...

    def word(mut self) raises -> Bool:
        """Whether a step since `clear` set the step word."""
        ...

    def least(mut self) raises -> Int64:
        """The first part (after MATCH_FOLD: the least distance)."""
        ...


struct _MatchHost(MatchExec, Movable):
    var at: MatchAt
    var i32: List[Int32]
    var i64: List[Int64]

    def __init__(out self, at: MatchAt, var i32: List[Int32], var i64: List[Int64]):
        self.at = at.copy()
        self.i32 = i32^
        self.i64 = i64^

    def run[STEP: Int](mut self, count: Int, by: Int64) raises:
        var pi = self.i32.unsafe_ptr()
        var pl = self.i64.unsafe_ptr()
        var at = self.at.copy()

        def one(t: Int) {imm at, imm pi, imm pl, imm by}:
            match_item[STEP](t, at, pi, pl, by)

        comptime edges = STEP == MATCH_START or STEP == MATCH_REACH or STEP == MATCH_STEP_L
        host_items(one, count, count + (self.at.m if edges else 0) + (self.at.l if STEP == MATCH_PART else 0))

    def clear(mut self) raises:
        self.i32[self.at.word] = Int32(0)

    def word(mut self) raises -> Bool:
        return self.i32[self.at.word] != 0

    def least(mut self) raises -> Int64:
        return self.i64[self.at.part]


struct _MatchDevice(MatchExec, Movable):
    var ctx: DeviceContext
    var at: MatchAt
    var i32: DeviceBuffer[DType.int32]
    var i64: DeviceBuffer[DType.int64]
    var step_word: DeviceBuffer[DType.int32]  # views of the two arenas
    var first_part: DeviceBuffer[DType.int64]

    def __init__(out self, at: MatchAt, i32: List[Int32], i64: List[Int64]) raises:
        var ctx = _dev_ctx()
        var ints = transfer_upload_list[DType.int32](ctx, i32, at.ints, at.ints)
        var longs = transfer_upload_list[DType.int64](ctx, i64, at.longs, at.longs)
        self.step_word = ints.create_sub_buffer[DType.int32](at.word, 1)
        self.first_part = longs.create_sub_buffer[DType.int64](at.part, 1)
        self.at = at.copy()
        self.i32 = ints^
        self.i64 = longs^
        self.ctx = ctx^

    def run[STEP: Int](mut self, count: Int, by: Int64) raises:
        self.ctx.enqueue_function[match_kernel[STEP]](
            Int32(count), Int32(self.at.s), Int32(self.at.l), Int32(self.at.m), self.i32.unsafe_ptr(),
            self.i64.unsafe_ptr(), by, grid_dim=_blocks(count), block_dim=CSG_TPB)

    def clear(mut self) raises:
        self.ctx.enqueue_memset(self.step_word, Int32(0))

    def word(mut self) raises -> Bool:
        var got = transfer_download_list[DType.int32](self.ctx, self.step_word, 1)
        return got[0] != 0

    def least(mut self) raises -> Int64:
        var got = transfer_download_list[DType.int64](self.ctx, self.first_part, 1)
        return got[0]


def _drive[E: MatchExec](mut e: E, s: Int, l: Int) raises:
    """The phases (the module note); refused when there is no full matching."""
    var none = Int64(0)  # (only the prices read the last word)
    e.clear()
    e.run[MATCH_START](s, none)
    if e.word():
        raise Error(MATCH_NONE_TEXT)
    var parts = (l + MATCH_CHUNK - 1) // MATCH_CHUNK
    while True:  # driver-loop: over the phases (each adds a pair at least)
        var turned = True
        while turned:  # driver-loop: trees until none gets anywhere
            e.run[MATCH_ROOTS](s, none)
            e.run[MATCH_BARE](l, none)
            var grown = True
            while grown:  # driver-loop: over the trees' levels (one word read per level)
                e.clear()
                e.run[MATCH_REACH](l, none)
                e.run[MATCH_FOLLOW](s, none)
                grown = e.word()
            e.clear()
            e.run[MATCH_TURN](s, none)
            turned = e.word()
        e.clear()
        e.run[MATCH_LEFT](s, none)
        if not e.word():
            return
        e.run[MATCH_NEAR_S](s, none)
        e.run[MATCH_NEAR_L](l, none)
        var nearer = True
        while nearer:  # driver-loop: over the rounds of the distances (one word read per round)
            e.clear()
            e.run[MATCH_STEP_L](l, none)
            e.run[MATCH_STEP_S](s, none)
            nearer = e.word()
        e.run[MATCH_PART](parts, none)
        e.run[MATCH_FOLD](1, none)
        var d = e.least()
        if d == MATCH_FAR:
            raise Error(MATCH_NONE_TEXT)
        e.run[MATCH_PRICE_S](s, d)
        e.run[MATCH_PRICE_L](l, d)


# ---------------------------------------------------------------- the graph


def _edges_kept(
    nr: Int, ptr: List[Int32], idx: _I32P, val: _F32P, mut kept_ptr: List[Int32], mut kept_idx: List[Int32],
    mut kept_val: List[Float32],
) raises:
    """The entries that are edges: a zero (and a subnormal, which float32 work reads as one) is none, an infinite or NaN
    one is refused. Rows over the host's cores."""
    var cnt = List[Int32](length=max(nr, 1), fill=Int32(0))
    var pp = _ip(ptr)
    var pc = _ip(cnt)

    def count(u: Int) {imm pp, imm val, imm pc}:
        var c = Int32(0)
        for e in range(Int(pp.unsafe_load(u)), Int(pp.unsafe_load(u + 1))):  # row u
            var a = abs(val.unsafe_load(e))
            if not (a <= Float32.MAX):
                pc.unsafe_store(u, Int32(-1))
                return
            if a >= Float32(1.1754943508222875e-38):
                c += 1
        pc.unsafe_store(u, c)

    var nnz = Int(ptr[nr])
    host_items(count, nr, nnz + nr)
    for u in range(nr):  # the rows' marks (one compare each)
        if cnt[u] < 0:
            raise Error("ValueError: matrix contains invalid numeric entries")
    kept_ptr = _offsets(cnt, nr)
    var m = Int(kept_ptr[nr])
    kept_idx = List[Int32](length=max(m, 1), fill=Int32(0))
    kept_val = List[Float32](length=max(m, 1), fill=Float32(0))
    var kp = _ip(kept_ptr)
    var ki = _ip(kept_idx)
    var kv = _fp(kept_val)

    def fill(u: Int) {imm pp, imm idx, imm val, imm kp, imm ki, imm kv}:
        var at = Int(kp.unsafe_load(u))
        for e in range(Int(pp.unsafe_load(u)), Int(pp.unsafe_load(u + 1))):  # row u
            var w = val.unsafe_load(e)
            if abs(w) >= Float32(1.1754943508222875e-38):
                ki.unsafe_store(at, idx.unsafe_load(e))
                kv.unsafe_store(at, w)
                at += 1

    host_items(fill, nr, nnz + nr)
    _ = len(ptr)  # read through its address above


def csg_full_matching(
    nr: Int, nc: Int, ptr: List[Int32], idx: _I32P, val: _F32P, maximize: Bool, mut rows: List[Int32],
    mut cols: List[Int32],
) raises:
    """`scipy.sparse.csgraph.min_weight_full_bipartite_matching` (the module note) of the nr x nc CSR matrix (ptr, idx,
    val), each row's columns ascending and different: the min(nr, nc) pairs, `rows` ascending. The graph is brought into
    its two forms (by row and by column) on the host, once per call, as every sparse admission is."""
    rows = List[Int32]()
    cols = List[Int32]()
    if nr == 0 or nc == 0:
        return
    var rp = List[Int32]()
    var ri = List[Int32]()
    var rv = List[Float32]()
    _edges_kept(nr, ptr, idx, val, rp, ri, rv)
    var m = Int(rp[nr])
    if m == 0:
        raise Error(MATCH_NONE_TEXT)
    var cp = List[Int32](length=nc + 1, fill=Int32(0))
    var ci = List[Int32](length=m, fill=Int32(0))
    var cv = List[Float32](length=m, fill=Float32(0))
    # the rows of the transpose are the columns of the matrix: the same grouping a CSC input takes
    if sparse_csc_to_csr[False](nc, nr, m, Int(rp.unsafe_ptr()), Int(ri.unsafe_ptr()), Int(rv.unsafe_ptr()),
                                Int(cp.unsafe_ptr()), Int(ci.unsafe_ptr()), Int(cv.unsafe_ptr()), 0) != 0:
        raise Error("ValueError: mojolearn: the graph holds a column index outside 0 .. " + String(nc - 1))
    var turned = nr > nc  # the smaller side is the columns
    var s = min(nr, nc)
    var l = max(nr, nc)
    var at = MatchAt(s, l, m)
    var i32 = List[Int32](length=at.ints, fill=Int32(-1))
    var i64 = List[Int64](length=at.longs, fill=Int64(0))
    var pi = i32.unsafe_ptr()
    var pl = i64.unsafe_ptr()
    # the largest exponent, a part of the edges per item
    var parts = (m + MATCH_CHUNK - 1) // MATCH_CHUNK
    var tops = List[Int32](length=parts, fill=Int32(0))
    var pt = _ip(tops)
    var pv = _fp(rv)

    def highest(t: Int) {imm pt, imm pv, imm m}:
        var top = Int32(0)
        for e in range(t * MATCH_CHUNK, min(m, (t + 1) * MATCH_CHUNK)):  # the part's edges
            top = max(top, Int32((bitcast[DType.uint32](pv.unsafe_load(e)) >> 23) & UInt32(255)))
        pt.unsafe_store(t, top)

    host_items(highest, parts, m)
    var top = 0
    for t in range(parts):  # the parts
        top = max(top, Int(tops[t]))
    var bits = match_bits(s)
    var ps = _ip(cp) if turned else _ip(rp)
    var vs = _fp(cv) if turned else pv
    var pq = _ip(rp) if turned else _ip(cp)
    var pn = _ip(ri) if turned else _ip(ci)
    var vl = pv if turned else _fp(cv)

    def words(t: Int) {imm at, imm pi, imm pl, imm ps, imm vs, imm pq, imm pn, imm vl, imm top, imm bits, imm maximize,
                       imm parts, imm m}:
        for e in range(t * MATCH_CHUNK, min(m, (t + 1) * MATCH_CHUNK)):  # the part's edges
            pl.unsafe_store(at.weight_s + e, match_whole(vs.unsafe_load(e), top, bits, maximize))
            pl.unsafe_store(at.weight_l + e, match_whole(vl.unsafe_load(e), top, bits, maximize))
            pi.unsafe_store(at.node + e, pn.unsafe_load(e))

    host_items(words, parts, 4 * m)
    for i in range(s + 1):  # the offsets
        i32[at.ptr_s + i] = ps.unsafe_load(i)
    for j in range(l + 1):
        i32[at.ptr_l + j] = pq.unsafe_load(j)
    _ = len(rp)  # read through their addresses above
    _ = len(ri)
    _ = len(rv)
    _ = len(cp)
    _ = len(ci)
    _ = len(cv)
    _ = len(tops)
    var mates: List[Int32]  # of the rows' side when the rows are the smaller one, else of the larger side
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var e = _MatchHost(at, i32^, i64^)
        _drive(e, s, l)
        mates = List[Int32](capacity=nr)
        for i in range(nr):  # the pairs
            mates.append(e.i32[(at.mate_l if turned else at.mate_s) + i])
        _ = e^
    else:
        var e = _MatchDevice(at, i32, i64)
        _drive(e, s, l)
        var view = e.i32.create_sub_buffer[DType.int32](at.mate_l if turned else at.mate_s, nr)
        mates = transfer_download_list[DType.int32](e.ctx, view, nr)
        _ = view^
        _ = e^
    for i in range(nr):  # the pairs, by row
        if mates[i] >= 0:
            rows.append(Int32(i))
            cols.append(mates[i])
