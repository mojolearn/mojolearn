# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FORMS AND TREES OF scipy.sparse.csgraph (lane w804, 2026-12-23; both columns: lane w809): the conversions between a
dense, a masked and a sparse graph, the tree of a list of predecessors, distances along given predecessors, and the K
shortest loopless paths (Yen). Weights are float64, the numbers the caller gave, held as 64-bit words
(core/d64_words.mojo: Apple's GPU has no float64), so a sum is IEEE's on every column. (The matching of most pairs is
x_neighbors/csgraph_match.mojo's.)

ONE BODY. `form_item[STEP]` is one node, one row, one cell or one (path, node) of a step. The CPU column runs the items
over its cores, a GPU column one thread each, and one driver issues the steps with the same decisions. An item writes
its own words, or takes an atomic integer minimum, and reads what earlier steps left, so both columns give the same
answer. What stays with the caller's thread is what a host call is packed with (the graph's entries brought together by
row, the answer's rows) and the choice of the next path among a few candidates. A dense graph that lies on the device is
read there and answered there (`*_lent`).

YEN'S SEARCHES. Each next path leaves the one found last at one of its nodes, and the searches from its nodes do not
depend on each other: they run side by side, each in rounds, every node taking in a round the least over the nodes before
it (Bellman and Ford's order; the lowest node on a tie, and an equal length never replaces the one held). That also
serves negative weights, as long as no cycle is negative.

CARE: once per call; no allocation, copy or call inside an item. No state."""
from std.atomic import Atomic
from max.gpu.host import DeviceBuffer, DeviceContext
from core.d64_words import D64_INF, D64_ONE, D64_SIGN, D64_ZERO, dadd, deq, disnan, dlt, dv, dw
from core.device_lent import LentSlots, lent_words
from core.device_write import on_device
from core.host_column import host_items
from core.lent_operand import LENT_RECAST, words_up
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_U8
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.session_context import sequence_ctx
from x_neighbors.lent_out import GraphLent
from core.sparse_typed import SparseTriples64, group_stable
from core.transfer import transfer_download_list, transfer_upload_into, transfer_upload_list
from x_decomp.graph_cells import SP_NO_PRED
from x_neighbors.csgraph_more import CsgOrder, csg_breadth_first
from x_neighbors.csgraph_run import (
    CSG_LVL_UNSET, CSG_TPB, CsgGraph, _blocks, _cycle_refused, _dev_ctx, _dev_scan, _dev_word, _gid, _F32P, _I32P,
)

comptime _U64P = MutPointer[UInt64, MutAnyOrigin]
comptime _U8P = MutPointer[UInt8, MutAnyOrigin]
comptime _FAR = Float64.MAX * Float64(2)

comptime FORM_TREE = 0  # a node: the least weight from its predecessor to it
comptime FORM_ROW = 1  # a row of the table: the least weight stored to each node, infinite where there is none
comptime FORM_BOTH = 2  # a cell of the table: the lesser of the two directions
comptime FORM_DENSE = 3  # a cell: null_value for an infinite one
comptime FORM_MASKED = 4  # a cell: 0 and its mask for an infinite one
comptime FORM_ALONG = 5  # a cell: the length of the way that the predecessors name
comptime FORM_NULLS = 6  # a cell of a dense graph: whether it is no edge
comptime FORM_COUNT = 7  # a row of a dense graph: how many edges
comptime FORM_GATHER = 8  # a row of a dense graph: its edges
comptime WAY_START = 9  # a node of a search: 0 at its start, else infinite
comptime WAY_ROUND = 10  # a node of a search: the least over the nodes before it
comptime FORM_EDGES = 11  # a cell of a dense graph: infinite where it is no arc (0, infinite or a NaN), as FORM_ROW leaves it
comptime FORM_BRANCH = 12  # a cell of a dense graph: whether it is no arc of the tree that the predecessors name
comptime WAY_LENGTH = 13  # a path: its arcs' weights added up from its first node

# the first int32 words: two words that a step lowers to a node's number, then the caller's flags
comptime WORD_RANGE = 0  # a predecessor that is no node, or a row that does not lead back to its source
comptime WORD_FOUND = 1  # an edge that is not there; a negative weight; a node that a round moved
comptime FLAG_DIRECTED = 2
comptime FLAG_ONES = 3  # every weight 1
comptime FLAG_NAN = 4  # a NaN is no edge
comptime FLAG_INF = 5  # an infinite entry is no edge
comptime FORM_WORDS = 6


# ---------------------------------------------------------------- the graph as the caller gave it


struct Arcs(Movable):
    """A graph's arcs by row: offsets, the nodes they lead to, their weights, each row in stored order."""
    var n: Int
    var starts: List[Int32]
    var to: List[Int32]
    var weights: List[Float64]

    def __init__(out self, n: Int):
        self.n = n
        self.starts = List[Int32](length=n + 1, fill=Int32(0))
        self.to = List[Int32]()
        self.weights = List[Float64]()


def _by_row(n: Int, rows: List[Int32], cols: List[Int32], vals: List[Float64]) raises -> Arcs:
    """The entries brought together by row, each row's in the order given."""
    var got = Arcs(n)
    var count = len(rows)
    if count == 0:
        return got^
    var order = List[Int32]()
    group_stable(n, n, rows, cols, got.starts, order)
    got.to = List[Int32](length=count, fill=Int32(0))
    got.weights = List[Float64](length=count, fill=0.0)
    var pt = got.to.unsafe_ptr()
    var pw = got.weights.unsafe_ptr()

    def take(k: Int) {imm order, imm cols, imm vals, imm pt, imm pw}:
        var e = Int(order[k])
        pt[unsafe_offset=k] = cols[e]
        pw[unsafe_offset=k] = vals[e]

    host_items(take, count, 2 * count)
    return got^


def arcs_of(given: SparseTriples64, n: Int, dense: Bool) raises -> Arcs:
    """The entries by row; of a dense graph an infinite entry or a NaN is no arc."""
    if not dense:
        return _by_row(n, given.rows, given.cols, given.vals)
    var kept = SparseTriples64()
    for e in range(len(given.vals)):  # small-loop(one test per entry of a dense graph, once per call)
        var v = given.vals[e]
        if v - v == 0.0:
            kept.rows.append(given.rows[e])
            kept.cols.append(given.cols[e])
            kept.vals.append(v)
    return _by_row(n, kept.rows, kept.cols, kept.vals)


# ---------------------------------------------------------------- the arrays


struct FormAt(Copyable, Movable):
    """Where each array stands in the two arenas. int32: the words above, the arcs' offsets (n + 1) and nodes (m), `c` cells
    (predecessors or a mask), then for `s` searches of n nodes the nodes shut, the nodes the first step may not take and
    the node before each, and the searches' starts. Words of float64: null_value, the arcs' weights (m), the table (b), and
    from `dist` on the answer."""
    var n: Int
    var starts: Int
    var to: Int
    var cells: Int
    var shut: Int
    var closed: Int
    var before: Int
    var origin: Int
    var ints: Int
    var weights: Int
    var table: Int
    var dist: Int
    var s: Int

    @always_inline
    def __init__(out self, n: Int, m: Int, c: Int, b: Int, s: Int):
        self.n = n
        self.starts = FORM_WORDS
        self.to = self.starts + n + 1
        self.cells = self.to + m
        self.shut = self.cells + c
        self.closed = self.shut + s * n
        self.before = self.closed + s * n
        self.origin = self.before + s * n
        self.ints = self.origin + s
        self.weights = 1
        self.table = 1 + m
        self.dist = self.table + b
        self.s = s


# ---------------------------------------------------------------- the items


@always_inline
def _endless(w: UInt64) -> Bool:
    return (w & ~D64_SIGN) == D64_INF


@always_inline
def _least_arc[oi: MutOrigin, ob: MutOrigin, //](
    u: Int, v: Int, at: FormAt, i32: MutPointer[Int32, oi], big: MutPointer[UInt64, ob], mut least: UInt64, mut met: Bool
):
    """`least` the least of itself (when `met`) and the weights stored from u to v, an infinite one included."""
    for e in range(Int(i32.unsafe_load(at.starts + u)), Int(i32.unsafe_load(at.starts + u + 1))):  # u's arcs
        if Int(i32.unsafe_load(at.to + e)) == v and (not met or dlt(big.unsafe_load(at.weights + e), least)):
            least = big.unsafe_load(at.weights + e)
            met = True


@always_inline
def form_item[oi: MutOrigin, ob: MutOrigin, //, STEP: Int](
    t: Int, at: FormAt, phase: Int, i32: MutPointer[Int32, oi], big: MutPointer[UInt64, ob]
):
    """Item t of a step (the words above)."""
    var n = at.n
    comptime if STEP == FORM_TREE:
        var p = Int(i32.unsafe_load(at.cells + t))
        if p < 0:
            return
        if p >= n:
            _ = Atomic.min(i32.unsafe_offset(WORD_RANGE), Int32(t))
            return
        var least = D64_ZERO
        var met = False
        _least_arc(p, t, at, i32, big, least, met)
        if i32.unsafe_load(FLAG_DIRECTED) == 0:
            _least_arc(t, p, at, i32, big, least, met)
        if not met:
            _ = Atomic.min(i32.unsafe_offset(WORD_FOUND), Int32(t))
        big.unsafe_store(at.dist + t, least)
    elif STEP == FORM_ROW:
        for v in range(n):  # the row's cells
            big.unsafe_store(at.table + t * n + v, D64_INF)
        for e in range(Int(i32.unsafe_load(at.starts + t)), Int(i32.unsafe_load(at.starts + t + 1))):  # its arcs
            var cell = at.table + t * n + Int(i32.unsafe_load(at.to + e))
            var w = D64_ONE if i32.unsafe_load(FLAG_ONES) != 0 else big.unsafe_load(at.weights + e)
            if dlt(w, big.unsafe_load(cell)):
                big.unsafe_store(cell, w)
            if dlt(w, D64_ZERO):
                _ = Atomic.min(i32.unsafe_offset(WORD_FOUND), Int32(t))
    elif STEP == FORM_BOTH:
        var u = t // n
        var v = t - u * n
        if u < v:  # the pair's two cells, written by one item
            var a = big.unsafe_load(at.table + t)
            var b = big.unsafe_load(at.table + v * n + u)
            var least = b if dlt(b, a) else a
            big.unsafe_store(at.table + t, least)
            big.unsafe_store(at.table + v * n + u, least)
    elif STEP == FORM_DENSE:
        if _endless(big.unsafe_load(at.table + t)):
            big.unsafe_store(at.table + t, big.unsafe_load(0))
    elif STEP == FORM_MASKED:
        if _endless(big.unsafe_load(at.table + t)):
            big.unsafe_store(at.table + t, D64_ZERO)
            i32.unsafe_store(at.cells + t, Int32(1))
    elif STEP == FORM_ALONG:
        var i = t // n
        var total = D64_ZERO
        var v = t - i * n
        var steps = 0
        while v != i:  # the way back to the source
            var p = Int(i32.unsafe_load(at.cells + i * n + v))
            if p < 0:
                total = big.unsafe_load(0)
                break
            if p >= n or steps >= n:
                _ = Atomic.min(i32.unsafe_offset(WORD_RANGE), Int32(i))
                break
            total = dadd(total, big.unsafe_load(at.table + p * n + v))
            v = p
            steps += 1
        big.unsafe_store(at.dist + t, total)
    elif STEP == FORM_NULLS:
        var x = big.unsafe_load(at.table + t)
        if deq(x, big.unsafe_load(0)) or (disnan(x) and i32.unsafe_load(FLAG_NAN) != 0) or (
                _endless(x) and i32.unsafe_load(FLAG_INF) != 0):
            i32.unsafe_store(at.cells + t, Int32(1))
    elif STEP == FORM_COUNT:
        var kept = 0
        for v in range(n):  # the row's cells
            if i32.unsafe_load(at.cells + t * n + v) == 0:
                kept += 1
        i32.unsafe_store(at.starts + t, Int32(kept))
    elif STEP == FORM_GATHER:
        var e = Int(i32.unsafe_load(at.starts + t))
        for v in range(n):  # the row's cells
            if i32.unsafe_load(at.cells + t * n + v) == 0:
                i32.unsafe_store(at.to + e, Int32(v))
                big.unsafe_store(at.weights + e, big.unsafe_load(at.table + t * n + v))
                e += 1
    elif STEP == WAY_START:
        var k = t // n
        var start = Int(i32.unsafe_load(at.origin + k))
        big.unsafe_store(at.dist + t, D64_ZERO if start < 0 or t - k * n == start else D64_INF)
        i32.unsafe_store(at.before + t, Int32(-1))
    elif STEP == FORM_EDGES:
        var x = big.unsafe_load(at.table + t)
        if (x & ~D64_SIGN) == D64_ZERO or disnan(x) or _endless(x):
            big.unsafe_store(at.table + t, D64_INF)
            return
        var w = D64_ONE if i32.unsafe_load(FLAG_ONES) != 0 else x
        big.unsafe_store(at.table + t, w)
        if dlt(w, D64_ZERO):
            _ = Atomic.min(i32.unsafe_offset(WORD_FOUND), Int32(t // n))
    elif STEP == FORM_BRANCH:
        var u = t // n
        var v = t - u * n
        var p = Int(i32.unsafe_load(at.shut + v))
        if p >= n:
            _ = Atomic.min(i32.unsafe_offset(WORD_RANGE), Int32(v))
        elif p == u and big.unsafe_load(at.table + t) == D64_INF:
            _ = Atomic.min(i32.unsafe_offset(WORD_FOUND), Int32(v))
        i32.unsafe_store(at.cells + t, Int32(0) if p == u else Int32(1))
    elif STEP == WAY_LENGTH:
        var total = D64_ZERO
        for k in range(t * n + 1, (t + 1) * n):  # the path's nodes, a negative one after its last
            var v = Int(i32.unsafe_load(at.shut + k))
            if v < 0:
                break
            total = dadd(total, big.unsafe_load(at.table + Int(i32.unsafe_load(at.shut + k - 1)) * n + v))
        big.unsafe_store(at.dist + t, total)
    else:
        comptime assert STEP == WAY_ROUND
        var k = t // n
        var v = t - k * n
        var start = Int(i32.unsafe_load(at.origin + k))
        var held = at.dist + phase * at.s * n
        var least = big.unsafe_load(held + t)
        var by = -1
        if v != start and i32.unsafe_load(at.shut + t) == 0:
            for u in range(n):  # the nodes before it
                var d = big.unsafe_load(held + k * n + u)
                var w = big.unsafe_load(at.table + u * n + v)
                if d == D64_INF or w == D64_INF or (u == start and i32.unsafe_load(at.closed + t) != 0):
                    continue
                var reach = dadd(d, w)
                if dlt(reach, least):
                    least = reach
                    by = u
        big.unsafe_store(at.dist + (1 - phase) * at.s * n + t, least)
        if by >= 0:
            i32.unsafe_store(at.before + t, Int32(by))
            _ = Atomic.min(i32.unsafe_offset(WORD_FOUND), Int32(v))


def form_kernel[STEP: Int](
    count: Int64, n: Int32, m: Int64, c: Int64, b: Int64, s: Int32, phase: Int32, i32: _I32P, big: _U64P
):
    var t = _gid()
    if t < Int(count):
        form_item[STEP](t, FormAt(Int(n), Int(m), Int(c), Int(b), Int(s)), Int(phase), i32, big)


# ---------------------------------------------------------------- where the steps run


struct _Laid(Movable):
    """The two arenas as the host fills them, and the sizes they were made of."""
    var n: Int
    var m: Int
    var c: Int
    var b: Int
    var s: Int
    var at: FormAt
    var i32: List[Int32]
    var big: List[UInt64]

    def __init__(out self, n: Int, m: Int, c: Int, b: Int, s: Int, answer: Int):
        self.n = n
        self.m = m
        self.c = c
        self.b = b
        self.s = s
        self.at = FormAt(n, m, c, b, s)
        self.i32 = List[Int32](length=self.at.ints, fill=Int32(0))
        self.big = List[UInt64](length=self.at.dist + answer, fill=D64_ZERO)

    def arcs(mut self, g: Arcs):
        """The graph's arcs into their places."""
        for u in range(self.n + 1):  # small-loop(one word per row, once per call)
            self.i32[self.at.starts + u] = g.starts[u]
        var pi = self.i32.unsafe_ptr()
        var pb = self.big.unsafe_ptr()
        var to = self.at.to
        var weights = self.at.weights

        def one(e: Int) {imm g, imm pi, imm pb, imm to, imm weights}:
            pi[unsafe_offset=to + e] = g.to[e]
            pb[unsafe_offset=weights + e] = dw(g.weights[e])

        host_items(one, len(g.to), 2 * len(g.to))

    def cells(mut self, given: List[Int32]):
        for k in range(len(given)):  # small-loop(one word per cell, once per call)
            self.i32[self.at.cells + k] = given[k]


trait FormExec:
    """Where the steps run."""

    def run[STEP: Int](mut self, count: Int, phase: Int, work: Int) raises:
        """The step's items 0 .. count - 1, about `work` operations in all."""
        ...

    def clear(mut self) raises:
        """The two step words to 'none'."""
        ...

    def word(mut self, which: Int) raises -> Int:
        """The lowest number a step since `clear` left in a step word; CSG_LVL_UNSET when none did."""
        ...

    def offsets(mut self) raises -> Int:
        """The n counts at `starts` into n + 1 offsets; their total."""
        ...

    def put(mut self, at: Int, given: List[Int32]) raises:
        ...

    def ints(mut self, at: Int, count: Int) raises -> List[Int32]:
        ...

    def numbers(mut self, at: Int, count: Int) raises -> List[Float64]:
        ...


struct _FormHost(FormExec, Movable):
    var laid: _Laid

    def __init__(out self, var laid: _Laid):
        self.laid = laid^

    def run[STEP: Int](mut self, count: Int, phase: Int, work: Int) raises:
        var pi = self.laid.i32.unsafe_ptr()
        var pb = self.laid.big.unsafe_ptr()
        var at = self.laid.at.copy()

        def one(t: Int) {imm at, imm phase, imm pi, imm pb}:
            form_item[STEP](t, at, phase, pi, pb)

        host_items(one, count, work)

    def clear(mut self) raises:
        self.laid.i32[WORD_RANGE] = CSG_LVL_UNSET
        self.laid.i32[WORD_FOUND] = CSG_LVL_UNSET

    def word(mut self, which: Int) raises -> Int:
        return Int(self.laid.i32[which])

    def offsets(mut self) raises -> Int:
        var run = 0
        for u in range(self.laid.n + 1):  # the running sum (serial by nature on the host)
            var here = Int(self.laid.i32[self.laid.at.starts + u]) if u < self.laid.n else 0
            self.laid.i32[self.laid.at.starts + u] = Int32(run)
            run += here
        return run

    def put(mut self, at: Int, given: List[Int32]) raises:
        for k in range(len(given)):  # small-loop(one word each)
            self.laid.i32[at + k] = given[k]

    def ints(mut self, at: Int, count: Int) raises -> List[Int32]:
        var got = List[Int32](capacity=count)
        for k in range(count):  # small-loop(the answer's words)
            got.append(self.laid.i32[at + k])
        return got^

    def numbers(mut self, at: Int, count: Int) raises -> List[Float64]:
        var got = List[Float64](capacity=count)
        for k in range(count):  # small-loop(the answer's words)
            got.append(dv(self.laid.big[at + k]))
        return got^


struct _FormDevice(FormExec, Movable):
    var ctx: DeviceContext
    var n: Int
    var m: Int
    var c: Int
    var b: Int
    var s: Int
    var i32: DeviceBuffer[DType.int32]
    var big: DeviceBuffer[DType.uint64]
    var step_words: DeviceBuffer[DType.int32]  # a view of the int32 arena

    def __init__(out self, laid: _Laid) raises:
        var ctx = _dev_ctx()
        var ints = transfer_upload_list[DType.int32](ctx, laid.i32, len(laid.i32), len(laid.i32))
        self.step_words = ints.create_sub_buffer[DType.int32](WORD_RANGE, 2)
        self.i32 = ints^
        self.big = transfer_upload_list[DType.uint64](ctx, laid.big, len(laid.big), len(laid.big))
        self.n = laid.n
        self.m = laid.m
        self.c = laid.c
        self.b = laid.b
        self.s = laid.s
        self.ctx = ctx^

    def __init__(out self, at: FormAt, m: Int, c: Int, b: Int, answer: Int, flags: List[Int32], null_value: Float64) raises:
        """The arenas of a call that was lent an array on the device (lane w911a): the host lays out the FORM_WORDS words of
        `flags` and null_value alone; the caller copies the rest in."""
        var ctx = _dev_ctx()
        var ints = ctx.enqueue_create_buffer[DType.int32](at.ints)
        ctx.enqueue_memset(ints, Int32(0))
        var head = ints.create_sub_buffer[DType.int32](0, FORM_WORDS)
        transfer_upload_into[DType.int32](ctx, head, flags, FORM_WORDS)
        var big = ctx.enqueue_create_buffer[DType.uint64](at.dist + answer)
        var first = big.create_sub_buffer[DType.uint64](0, 1)
        var null_words: List[UInt64] = [dw(null_value)]
        transfer_upload_into[DType.uint64](ctx, first, null_words, 1)
        self.step_words = ints.create_sub_buffer[DType.int32](WORD_RANGE, 2)
        self.i32 = ints^
        self.big = big^
        self.n = at.n
        self.m = m
        self.c = c
        self.b = b
        self.s = at.s
        self.ctx = ctx^

    def run[STEP: Int](mut self, count: Int, phase: Int, work: Int) raises:
        if count <= 0:
            return
        self.ctx.enqueue_function[form_kernel[STEP]](
            Int64(count), Int32(self.n), Int64(self.m), Int64(self.c), Int64(self.b), Int32(self.s), Int32(phase),
            self.i32.unsafe_ptr(), self.big.unsafe_ptr(), grid_dim=_blocks(count), block_dim=CSG_TPB)

    def clear(mut self) raises:
        self.ctx.enqueue_memset(self.step_words, CSG_LVL_UNSET)

    def word(mut self, which: Int) raises -> Int:
        return _dev_word(self.ctx, self.i32, which)

    def offsets(mut self) raises -> Int:
        var counts = self.i32.create_sub_buffer[DType.int32](FORM_WORDS, self.n)
        var off = _dev_scan(self.ctx, counts, self.n)
        var src = off.create_sub_buffer[DType.int32](0, self.n + 1)
        var dst = self.i32.create_sub_buffer[DType.int32](FORM_WORDS, self.n + 1)
        self.ctx.enqueue_copy(dst_buf=dst, src_buf=src)
        var total = _dev_word(self.ctx, off, self.n)  # waits, past the copy
        _ = src^
        _ = dst^
        _ = off^
        _ = counts^
        return total

    def put(mut self, at: Int, given: List[Int32]) raises:
        var view = self.i32.create_sub_buffer[DType.int32](at, len(given))
        transfer_upload_into[DType.int32](self.ctx, view, given, len(given))

    def ints(mut self, at: Int, count: Int) raises -> List[Int32]:
        if count <= 0:
            return List[Int32]()
        var view = self.i32.create_sub_buffer[DType.int32](at, count)
        return transfer_download_list[DType.int32](self.ctx, view, count)

    def numbers(mut self, at: Int, count: Int) raises -> List[Float64]:
        if count <= 0:
            return List[Float64]()
        var view = self.big.create_sub_buffer[DType.uint64](at, count)
        var words = transfer_download_list[DType.uint64](self.ctx, view, count)
        var got = List[Float64](capacity=count)
        for k in range(count):  # small-loop(the answer's words)
            got.append(dv(words[k]))
        return got^


# ---------------------------------------------------------------- the conversions


struct DenseForm(Movable):
    """An n x n graph and, where it was asked for, its mask (1: no edge)."""
    var values: List[Float64]
    var mask: List[Int32]

    def __init__(out self, var values: List[Float64], var mask: List[Int32]):
        self.values = values^
        self.mask = mask^


def _dense_steps[E: FormExec](mut e: E, at: FormAt, m: Int, masked: Bool) raises -> DenseForm:
    var n = at.n
    e.run[FORM_ROW](n, 0, n * n + m)
    if masked:
        e.run[FORM_MASKED](n * n, 0, n * n)
        return DenseForm(e.numbers(at.table, n * n), e.ints(at.cells, n * n))
    e.run[FORM_DENSE](n * n, 0, n * n)
    return DenseForm(e.numbers(at.table, n * n), List[Int32]())


def dense_form(g: Arcs, null_value: Float64, masked: Bool) raises -> DenseForm:
    """`csgraph_to_dense` (null_value where no edge is stored, the least of those stored twice) or, `masked`,
    `csgraph_to_masked` (0 there, and the mask). A stored infinite weight is no edge, as SciPy reads it."""
    var n = g.n
    var m = len(g.to)
    var laid = _Laid(n, m, n * n if masked else 0, n * n, 0, 0)
    laid.arcs(g)
    laid.big[0] = dw(null_value)
    var at = laid.at.copy()
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var e = _FormHost(laid^)
        return _dense_steps(e, at, m, masked)
    else:
        var e = _FormDevice(laid)
        return _dense_steps(e, at, m, masked)


def _null_steps[E: FormExec](mut e: E, at: FormAt) raises -> List[Int32]:
    e.run[FORM_NULLS](at.n * at.n, 0, 4 * at.n * at.n)
    return e.ints(at.cells, at.n * at.n)


def null_mask(v: List[Float64], n: Int, null_value: Float64, nan_null: Bool, infinity_null: Bool) raises -> List[Int32]:
    """`csgraph_masked_from_dense`'s mask of the n x n numbers `v`: 1 where there is no edge."""
    var laid = _dense_laid(v, n, 0, null_value, nan_null, infinity_null)
    var at = laid.at.copy()
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var e = _FormHost(laid^)
        return _null_steps(e, at)
    else:
        var e = _FormDevice(laid)
        return _null_steps(e, at)


@always_inline
def _nan_flag(null_value: Float64, nan_null: Bool) -> Int32:
    return Int32(1 if nan_null or null_value != null_value else 0)


@always_inline
def _infinity_flag(null_value: Float64, infinity_null: Bool) -> Int32:
    return Int32(1 if infinity_null or (null_value == null_value and null_value - null_value != 0.0) else 0)


def _dense_laid(
    v: List[Float64], n: Int, m: Int, null_value: Float64, nan_null: Bool, infinity_null: Bool
) -> _Laid:
    var laid = _Laid(n, m, n * n, n * n, 0, 0)
    laid.big[0] = dw(null_value)
    # a null_value that is a NaN or infinite sets that kind's own flag, as SciPy's does
    laid.i32[FLAG_NAN] = _nan_flag(null_value, nan_null)
    laid.i32[FLAG_INF] = _infinity_flag(null_value, infinity_null)
    var table = laid.at.table
    var pb = laid.big.unsafe_ptr()

    def one(k: Int) {imm v, imm pb, imm table}:
        pb[unsafe_offset=table + k] = dw(v[k])

    host_items(one, n * n, n * n)
    _ = len(laid.big)  # written through its address above
    return laid^


def _sparse_steps[E: FormExec](mut e: E, at: FormAt, nulls: Bool) raises -> Arcs:
    var n = at.n
    if nulls:
        e.run[FORM_NULLS](n * n, 0, 4 * n * n)
    e.run[FORM_COUNT](n, 0, n * n)
    var kept = e.offsets()
    e.run[FORM_GATHER](n, 0, n * n)
    var got = Arcs(n)
    got.starts = e.ints(at.starts, n + 1)
    got.to = e.ints(at.to, kept)
    got.weights = e.numbers(at.weights, kept)
    return got^


def sparse_form(
    v: List[Float64], mask: List[Int32], n: Int, null_value: Float64, nan_null: Bool, infinity_null: Bool
) raises -> Arcs:
    """`csgraph_from_masked` of the n x n numbers `v` and their mask, or `csgraph_from_dense` when `mask` is empty."""
    if n == 0:
        return Arcs(0)
    var laid = _dense_laid(v, n, n * n, null_value, nan_null, infinity_null)
    laid.cells(mask)
    var at = laid.at.copy()
    var nulls = len(mask) == 0
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var e = _FormHost(laid^)
        return _sparse_steps(e, at, nulls)
    else:
        var e = _FormDevice(laid)
        return _sparse_steps(e, at, nulls)


# ---------------------------------------------------------------- trees and distances


def _tree_check[E: FormExec](mut e: E, n: Int, before: Int) raises:
    """The refusals of a tree, from the two step words; the nodes' predecessors stand at int32 word `before`."""
    var bad = e.word(WORD_RANGE)
    if bad != Int(CSG_LVL_UNSET):
        raise Error("ValueError: mojolearn.sparse.csgraph.reconstruct_path: predecessors names node "
                    + String(e.word(before + bad)) + " of " + String(n))
    bad = e.word(WORD_FOUND)
    if bad != Int(CSG_LVL_UNSET):
        raise Error("ValueError: mojolearn.sparse.csgraph.reconstruct_path: the graph has no edge from "
                    + String(e.word(before + bad)) + " to " + String(bad) + ", which predecessors names")


def _tree_steps[E: FormExec](mut e: E, at: FormAt, m: Int) raises -> List[Float64]:
    e.clear()
    e.run[FORM_TREE](at.n, 0, 2 * m + at.n)
    _tree_check(e, at.n, at.cells)
    return e.numbers(at.dist, at.n)


def tree_of(g: Arcs, pred: List[Int32], directed: Bool) raises -> Arcs:
    """`reconstruct_path`: an arc from each node's predecessor to it, with the graph's weight, by row and then column."""
    var n = g.n
    var m = len(g.to)
    var laid = _Laid(n, m, n, 0, 0, n)
    laid.arcs(g)
    laid.cells(pred)
    laid.i32[FLAG_DIRECTED] = Int32(1 if directed else 0)
    var at = laid.at.copy()
    var weights: List[Float64]
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var e = _FormHost(laid^)
        weights = _tree_steps(e, at, m)
    else:
        var e = _FormDevice(laid)
        weights = _tree_steps(e, at, m)
    var heads = List[Int32]()
    var tails = List[Int32]()
    var kept = List[Float64]()
    for v in range(n):  # small-loop(the answer's arcs, once per call)
        if pred[v] >= 0:
            heads.append(pred[v])
            tails.append(Int32(v))
            kept.append(weights[v])
    return _by_row(n, heads, tails, kept)


def _along_steps[E: FormExec](mut e: E, at: FormAt, m: Int, directed: Bool) raises -> List[Float64]:
    _along_run(e, at, m, directed)
    return e.numbers(at.dist, at.n * at.n)


def _along_run[E: FormExec](mut e: E, at: FormAt, m: Int, directed: Bool) raises:
    """The steps of `construct_dist_matrix`, its answer left at `at.dist`."""
    e.run[FORM_ROW](at.n, 0, at.n * at.n + m)
    _along_table(e, at, directed)


def _along_table[E: FormExec](mut e: E, at: FormAt, directed: Bool) raises:
    """`_along_run` past the making of its table."""
    var n = at.n
    if not directed:
        e.run[FORM_BOTH](n * n, 0, n * n)
    e.clear()
    e.run[FORM_ALONG](n * n, 0, 8 * n * n)
    var bad = e.word(WORD_RANGE)
    if bad != Int(CSG_LVL_UNSET):
        raise Error("ValueError: mojolearn.sparse.csgraph.construct_dist_matrix: row " + String(bad)
                    + " of predecessors does not lead back to its source")


def distances_along(g: Arcs, pred: List[Int32], directed: Bool, null_value: Float64) raises -> List[Float64]:
    """`construct_dist_matrix`: the lengths of the ways that an n x n table of predecessors names, a row a source; each
    way's weights are added from its end back, as SciPy adds them."""
    var n = g.n
    var m = len(g.to)
    var laid = _Laid(n, m, n * n, n * n, 0, n * n)
    laid.arcs(g)
    laid.cells(pred)
    laid.big[0] = dw(null_value)
    var at = laid.at.copy()
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var e = _FormHost(laid^)
        return _along_steps(e, at, m, directed)
    else:
        var e = _FormDevice(laid)
        return _along_steps(e, at, m, directed)


# ---------------------------------------------------------------- a call that was lent its arrays on the device (lane w911a)
#
# A dense graph (float64, or float32 widened there: exact), a mask or predecessors that lie on the device: copied into the
# arenas there, the steps above, and the answers left on the device (x_neighbors/lent_out.mojo). One array of a call may be
# the host's: it goes up once, as before. A dense graph has one entry a cell, so its table is the graph itself with every
# cell that is no arc made infinite (FORM_EDGES), the words that FORM_ROW makes of the same arcs; no list of arcs is made.


def mask_cells_kernel(src: _U8P, cells: _I32P, count: Int64):
    """One byte of a mask per thread, as the int32 cell the steps read."""
    var t = _gid()
    if t < Int(count):
        cells.unsafe_store(t, Int32(1 if src.unsafe_load(t) != 0 else 0))


def mask_bytes_kernel(cells: _I32P, dst: _U8P, count: Int64):
    """One cell per thread, as the byte of the answer's mask."""
    var t = _gid()
    if t < Int(count):
        dst.unsafe_store(t, UInt8(cells.unsafe_load(t)))


def table_lent_bits(dtype: Int) -> Int:
    """The lent word (core/lent_operand.mojo) of a graph read as float64 whose dtype word is `dtype`: a float32 one on the
    device is widened there; a host one is float64 already (the call cast it)."""
    if not on_device(dtype):
        return 0
    return 1 | (1 << LENT_RECAST) if (dtype & 255) == MEMBER_F32 else 1


def pattern_kernel(table: _U64P, dst: _F32P, count: Int64):
    """One cell per thread: 1 for an arc of the table, else 0, as the walks read a dense graph."""
    var t = _gid()
    if t < Int(count):
        dst.unsafe_store(t, Float32(0) if table.unsafe_load(t) == D64_INF else Float32(1))


def _lent_dense(e: _FormDevice, at: FormAt, v: Int, dtype: Int) raises:
    """The n x n numbers at `v`, of dtype word `dtype`, into the table. The session's queue, which may still write them, has
    drained."""
    var cells = at.n * at.n
    var given = words_up[DType.uint64](e.ctx, v, cells, table_lent_bits(dtype), 0)
    e.ctx.enqueue_copy(dst_buf=e.big.create_sub_buffer[DType.uint64](at.table, cells), src_buf=given)
    e.ctx.synchronize()
    _ = given^  # read by the copy above


def _null_words(null_value: Float64, nan_null: Bool, infinity_null: Bool) -> List[Int32]:
    var words = List[Int32](length=FORM_WORDS, fill=Int32(0))
    words[FLAG_NAN] = _nan_flag(null_value, nan_null)
    words[FLAG_INF] = _infinity_flag(null_value, infinity_null)
    return words^


def _edges_lent(v: Int, dtype: Int, at: FormAt, m: Int, c: Int, answer: Int, flags: List[Int32], null_value: Float64
) raises -> _FormDevice:
    """The arenas with the table of the dense graph at `v` (dtype word `dtype`), infinite where there is no arc; the second
    step word says whether an arc is negative."""
    sequence_ctx().synchronize()
    var cells = at.n * at.n
    var e = _FormDevice(at, m, c, cells, answer, flags, null_value)
    _lent_dense(e, at, v, dtype)
    e.clear()
    e.run[FORM_EDGES](cells, 0, 0)
    return e^


def _keep_sparse(mut e: _FormDevice, at: FormAt, mut stay: GraphLent) raises -> Int:
    """The cells that are not masked as the offsets, nodes and weights of the next three answers; how many there are (at
    most the arcs the arenas have room for)."""
    var n = at.n
    e.run[FORM_COUNT](n, 0, 0)
    var kept = e.offsets()
    e.run[FORM_GATHER](n, 0, 0)
    stay.keep_wide(e.ctx, e.i32.create_sub_buffer[DType.int32](at.starts, n + 1), n + 1)
    stay.keep_ids(e.ctx, e.i32.create_sub_buffer[DType.int32](at.to, e.m), kept)
    stay.keep_as[DType.uint64](e.ctx, e.big.create_sub_buffer[DType.uint64](at.weights, e.m), MEMBER_F64, kept)
    return kept


def _keep_table_and_mask(e: _FormDevice, at: FormAt, mut stay: GraphLent) raises:
    """The table and the cells' marks, a byte each, as the next two answers."""
    var cells = at.n * at.n
    var bytes = e.ctx.enqueue_create_buffer[DType.uint8](cells)
    var marks = e.i32.create_sub_buffer[DType.int32](at.cells, cells)
    e.ctx.enqueue_function[mask_bytes_kernel](
        marks.unsafe_ptr(), bytes.unsafe_ptr(), Int64(cells), grid_dim=_blocks(cells), block_dim=CSG_TPB)
    stay.keep_as[DType.uint64](e.ctx, e.big.create_sub_buffer[DType.uint64](at.table, cells), MEMBER_F64, cells)
    stay.keep_as[DType.uint8](e.ctx, bytes, MEMBER_U8, cells)
    _ = marks^
    _ = bytes^


def dense_form_lent(v: Int, dtype: Int, n: Int, null_value: Float64, masked: Bool, mut stay: GraphLent) raises:
    """`dense_form` of a dense graph of n >= 1 nodes at `v`: the table, and `masked` its mask, as the next answers."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
    else:
        var cells = n * n
        var c = cells if masked else 0
        var at = FormAt(n, 0, c, cells, 0)
        var e = _edges_lent(v, dtype, at, 0, c, 0, List[Int32](length=FORM_WORDS, fill=Int32(0)), null_value)
        if masked:
            e.run[FORM_MASKED](cells, 0, 0)
            _keep_table_and_mask(e, at, stay)
        else:
            e.run[FORM_DENSE](cells, 0, 0)
            stay.keep_as[DType.uint64](e.ctx, e.big.create_sub_buffer[DType.uint64](at.table, cells), MEMBER_F64, cells)
        _ = e^  # the arenas, past the copies above


def tree_lent(
    v: Int, dtype: Int, pred: Int, pred_there: Bool, n: Int, start: Int, directed: Bool, mut stay: GraphLent
) raises -> Int:
    """`tree_of` of a dense graph of n >= 1 nodes at `v` and the n int32 predecessors at `pred`, or (`pred` 0) those of the
    breadth-first walk from `start`: its offsets, nodes and weights as the next three answers of `stay`; its arcs."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
    else:
        var cells = n * n
        var at = FormAt(n, n, cells, cells, 1)  # (a tree has at most an arc a node)
        var e = _edges_lent(v, dtype, at, n, cells, 0, List[Int32](length=FORM_WORDS, fill=Int32(0)), 0.0)
        var there = pred_there
        var address = pred
        var walk = CsgOrder()
        if pred == 0:
            var pattern = e.ctx.enqueue_create_buffer[DType.float32](cells)
            var table = e.big.create_sub_buffer[DType.uint64](at.table, cells)
            e.ctx.enqueue_function[pattern_kernel](
                table.unsafe_ptr(), pattern.unsafe_ptr(), Int64(cells), grid_dim=_blocks(cells), block_dim=CSG_TPB)
            e.ctx.synchronize()
            var slots = LentSlots()
            var word = slots.word(Int(pattern.unsafe_ptr()), cells, True)
            walk = csg_breadth_first(CsgGraph(n, 0, 0, 0, 0, word), start, directed)
            slots.keep()
            _ = table^
            _ = pattern^
            address = walk.stay.address(1)
            there = True
        var given = lent_words[DType.int32](e.ctx, address, n, there)
        e.ctx.enqueue_copy(dst_buf=e.i32.create_sub_buffer[DType.int32](at.shut, n), src_buf=given)
        if not directed:
            e.run[FORM_BOTH](cells, 0, 0)
        e.clear()
        e.run[FORM_BRANCH](cells, 0, 0)
        _tree_check(e, n, at.shut)  # (waits)
        _ = given^
        _ = walk^
        var kept = _keep_sparse(e, at, stay)
        _ = e^  # the arenas, past the copies above
        return kept


def sparse_form_lent(
    v: Int, v_dtype: Int, mask: Int, mask_there: Bool, n: Int, null_value: Float64, nan_null: Bool, infinity_null: Bool,
    mut stay: GraphLent,
) raises -> Int:
    """`sparse_form` (n >= 1; `mask` 0: `csgraph_from_dense`) of the numbers at `v`, of dtype word `v_dtype`, with its
    offsets, nodes and weights as the next three answers of `stay`; the edges stored."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
    else:
        sequence_ctx().synchronize()
        var cells = n * n
        var at = FormAt(n, cells, cells, cells, 0)
        var e = _FormDevice(at, cells, cells, cells, 0, _null_words(null_value, nan_null, infinity_null), null_value)
        _lent_dense(e, at, v, v_dtype)
        if mask == 0:
            e.run[FORM_NULLS](cells, 0, 0)
        else:
            var given = lent_words[DType.uint8](e.ctx, mask, cells, mask_there)
            var to = e.i32.create_sub_buffer[DType.int32](at.cells, cells)
            e.ctx.enqueue_function[mask_cells_kernel](
                given.unsafe_ptr(), to.unsafe_ptr(), Int64(cells), grid_dim=_blocks(cells), block_dim=CSG_TPB)
            e.ctx.synchronize()
            _ = given^  # read by the launch above
            _ = to^
        var kept = _keep_sparse(e, at, stay)
        _ = e^  # the arenas, past the copies above
        return kept


def null_mask_lent(
    v: Int, dtype: Int, n: Int, null_value: Float64, nan_null: Bool, infinity_null: Bool, mut stay: GraphLent
) raises:
    """`null_mask` of n x n >= 1 numbers at `v`, of dtype word `dtype`: the numbers as float64 and the mask as the next two
    answers."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
    else:
        sequence_ctx().synchronize()
        var cells = n * n
        var at = FormAt(n, 0, cells, cells, 0)
        var e = _FormDevice(at, 0, cells, cells, 0, _null_words(null_value, nan_null, infinity_null), null_value)
        _lent_dense(e, at, v, dtype)
        e.run[FORM_NULLS](cells, 0, 0)
        _keep_table_and_mask(e, at, stay)
        _ = e^


def distances_table_lent(
    v: Int, dtype: Int, pred: Int, pred_there: Bool, n: Int, directed: Bool, null_value: Float64, mut stay: GraphLent
) raises:
    """`distances_along` of a dense graph of n >= 1 nodes at `v` and the n x n int32 predecessors at `pred`, either on the
    device: the lengths as the next answer."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
    else:
        var cells = n * n
        var at = FormAt(n, 0, cells, cells, 0)
        var e = _edges_lent(v, dtype, at, 0, cells, cells, List[Int32](length=FORM_WORDS, fill=Int32(0)), null_value)
        var given = lent_words[DType.int32](e.ctx, pred, cells, pred_there)
        e.ctx.enqueue_copy(dst_buf=e.i32.create_sub_buffer[DType.int32](at.cells, cells), src_buf=given)
        _along_table(e, at, directed)  # (waits: it reads a step word)
        _ = given^
        stay.keep_as[DType.uint64](e.ctx, e.big.create_sub_buffer[DType.uint64](at.dist, cells), MEMBER_F64, cells)
        _ = e^


def distances_along_lent(g: Arcs, pred: Int, directed: Bool, null_value: Float64, mut stay: GraphLent) raises:
    """`distances_along` (n >= 1) of an n x n int32 table lent at device `pred`: the lengths as the next answer."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
    else:
        sequence_ctx().synchronize()
        var n = g.n
        var m = len(g.to)
        var cells = n * n
        var at = FormAt(n, m, cells, cells, 0)
        var e = _FormDevice(at, m, cells, cells, cells, List[Int32](length=FORM_WORDS, fill=Int32(0)), null_value)
        var starts = e.i32.create_sub_buffer[DType.int32](at.starts, n + 1)
        transfer_upload_into[DType.int32](e.ctx, starts, g.starts, n + 1)
        if m > 0:
            var to = e.i32.create_sub_buffer[DType.int32](at.to, m)
            transfer_upload_into[DType.int32](e.ctx, to, g.to, m)
            var words = List[UInt64](length=m, fill=D64_ZERO)
            var pw = words.unsafe_ptr()

            def one(k: Int) {imm g, imm pw}:
                pw[unsafe_offset=k] = dw(g.weights[k])

            host_items(one, m, m)
            var weights = e.big.create_sub_buffer[DType.uint64](at.weights, m)
            transfer_upload_into[DType.uint64](e.ctx, weights, words, m)
        var given = lent_words[DType.int32](e.ctx, pred, cells, True)
        e.ctx.enqueue_copy(dst_buf=e.i32.create_sub_buffer[DType.int32](at.cells, cells), src_buf=given)
        _along_run(e, at, m, directed)  # (waits: it reads a step word)
        _ = given^
        stay.keep_as[DType.uint64](e.ctx, e.big.create_sub_buffer[DType.uint64](at.dist, cells), MEMBER_F64, cells)
        _ = e^


# ---------------------------------------------------------------- the K shortest loopless paths


struct Way(Copyable, Movable):
    """A path: its nodes from the source to the sink, and its length."""
    var nodes: List[Int]
    var length: Float64

    def __init__(out self):
        self.nodes = List[Int]()
        self.length = _FAR


def _shorter(a: Way, b: Way) -> Bool:
    """By length, then by the nodes in order."""
    if a.length != b.length:
        return a.length < b.length
    for k in range(min(len(a.nodes), len(b.nodes))):  # small-loop(one path's nodes)
        if a.nodes[k] != b.nodes[k]:
            return a.nodes[k] < b.nodes[k]
    return len(a.nodes) < len(b.nodes)


def _same_start(a: Way, b: Way, count: Int) -> Bool:
    if len(a.nodes) <= count:
        return False
    for k in range(count):  # small-loop(one path's nodes)
        if a.nodes[k] != b.nodes[k]:
            return False
    return True


def _rounds[E: FormExec](mut e: E, at: FormAt, count: Int) raises -> Int:
    """The rounds of `count` searches until no node moves; the lowest node that the n-th round still moved, which only a
    negative cycle does, or CSG_LVL_UNSET."""
    var n = at.n
    e.run[WAY_START](count * n, 0, count * n)
    var moved = Int(CSG_LVL_UNSET)
    for r in range(n):  # driver-loop: over the rounds (one word read per round)
        e.clear()
        e.run[WAY_ROUND](count * n, r % 2, count * n * n)
        moved = e.word(WORD_FOUND)
        if moved == Int(CSG_LVL_UNSET):
            break
    return moved


def _searched[E: FormExec](
    mut e: E, at: FormAt, sink: Int, origins: List[Int32], shut: List[Int32], closed: List[Int32]
) raises -> List[List[Int]]:
    """Per search the shortest path from its start to the sink over the nodes that are not shut, whose first step takes no
    closed node; empty when there is none."""
    var n = at.n
    var count = len(origins)
    e.put(at.origin, origins)
    e.put(at.shut, shut)
    e.put(at.closed, closed)
    var moved = _rounds(e, at, count)
    if moved != Int(CSG_LVL_UNSET):
        _cycle_refused(moved)
    var before = e.ints(at.before, count * n)
    var paths = List[List[Int]](capacity=count)
    for k in range(count):  # small-loop(the searches)
        var path = List[Int]()
        var v = sink
        while v >= 0 and v != Int(origins[k]):  # the way back (each node once)
            path.append(v)
            v = Int(before[k * n + v])
        if v < 0:
            path.clear()
        else:
            path.append(v)
            path.reverse()
        paths.append(path^)
    return paths^


def _measured[E: FormExec](mut e: E, at: FormAt, var paths: List[List[Int]]) raises -> List[Way]:
    """Each path (at most `at.s` of them) with its length, its weights added from the source on: one step over the paths, so
    the table of weights stays where it is and one number a path comes back."""
    var n = at.n
    var count = len(paths)
    var made = List[Way](capacity=count)
    if count == 0:
        return made^
    var cells = List[Int32](length=count * n, fill=Int32(-1))
    for p in range(count):  # small-loop(the paths)
        for k in range(len(paths[p])):  # its nodes
            cells[p * n + k] = Int32(paths[p][k])
    e.put(at.shut, cells)
    e.run[WAY_LENGTH](count, 0, count * n)
    var lengths = e.numbers(at.dist, count)
    for p in range(count):  # small-loop(the paths)
        var one = Way()
        one.length = lengths[p]
        one.nodes = paths[p].copy()
        made.append(one^)
    return made^


def _ways[E: FormExec](
    mut e: E, at: FormAt, m: Int, directed: Bool, source: Int, sink: Int, most: Int
) raises -> List[Way]:
    e.clear()
    e.run[FORM_ROW](at.n, 0, at.n * at.n + m)
    return _ways_of_table(e, at, directed, source, sink, most)


def _ways_of_table[E: FormExec](
    mut e: E, at: FormAt, directed: Bool, source: Int, sink: Int, most: Int
) raises -> List[Way]:
    """Yen's method over the table that a step left, with its word for a negative weight."""
    var n = at.n
    var negative = e.word(WORD_FOUND) != Int(CSG_LVL_UNSET)
    if not directed:
        e.run[FORM_BOTH](n * n, 0, n * n)
    if negative:
        # from a start of 0 at every node a round still moves one after n of them exactly when some cycle is negative
        var everywhere: List[Int32] = [Int32(-1)]
        e.put(at.origin, everywhere)
        var moved = _rounds(e, at, 1)
        if moved != Int(CSG_LVL_UNSET):
            _cycle_refused(moved)
    var found = List[Way]()
    var starts: List[Int32] = [Int32(source)]
    var none = List[Int32](length=n, fill=Int32(0))
    var first = _searched(e, at, sink, starts, none, none)
    if len(first[0]) == 0:
        return found^
    found = _measured(e, at, first^)
    var waiting = List[Way]()
    while len(found) < most:  # driver-loop: over the paths asked for
        var last = found[len(found) - 1].copy()
        var spurs = len(last.nodes) - 1
        if spurs > 0:
            var origins = List[Int32](capacity=spurs)
            var shut = List[Int32](length=spurs * n, fill=Int32(0))
            var closed = List[Int32](length=spurs * n, fill=Int32(0))
            for i in range(spurs):  # small-loop(the last path's nodes)
                origins.append(Int32(last.nodes[i]))
                for k in range(i):  # the part they share
                    shut[i * n + last.nodes[k]] = Int32(1)
                for k in range(len(found)):  # small-loop(the paths found)
                    if _same_start(found[k], last, i + 1):
                        closed[i * n + found[k].nodes[i + 1]] = Int32(1)
            var tails = _searched(e, at, sink, origins, shut, closed)
            var paths = List[List[Int]](capacity=spurs)
            for i in range(spurs):  # small-loop(the last path's nodes)
                if len(tails[i]) == 0:
                    continue
                var nodes = List[Int](capacity=i + len(tails[i]))
                for k in range(i):  # small-loop(the part they share)
                    nodes.append(last.nodes[k])
                nodes.extend(tails[i].copy())
                paths.append(nodes^)
            var made = _measured(e, at, paths^)
            for i in range(len(made)):  # small-loop(the new candidates)
                var known = False
                for k in range(len(waiting)):  # small-loop(the candidates)
                    if not _shorter(waiting[k], made[i]) and not _shorter(made[i], waiting[k]):
                        known = True
                if not known:
                    waiting.append(made[i].copy())
        if len(waiting) == 0:
            break
        var least = 0
        for k in range(1, len(waiting)):  # small-loop(the candidates)
            if _shorter(waiting[k], waiting[least]):
                least = k
        found.append(waiting.pop(least))
    return found^


def shortest_ways(
    g: Arcs, directed: Bool, unweighted: Bool, source: Int, sink: Int, most: Int
) raises -> List[Way]:
    """Yen's method: the shortest path, then each next one the shortest that leaves an earlier one at some node (the module
    note). A negative cycle is refused."""
    var n = g.n
    var m = len(g.to)
    var laid = _Laid(n, m, 0, n * n, n, 2 * n * n)
    laid.arcs(g)
    laid.i32[FLAG_ONES] = Int32(1 if unweighted else 0)
    var at = laid.at.copy()
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var e = _FormHost(laid^)
        return _ways(e, at, m, directed, source, sink, most)
    else:
        var e = _FormDevice(laid)
        return _ways(e, at, m, directed, source, sink, most)


def shortest_ways_lent(
    v: Int, dtype: Int, n: Int, directed: Bool, unweighted: Bool, source: Int, sink: Int, most: Int, want_pred: Bool,
    mut stay: GraphLent,
) raises -> Int:
    """`shortest_ways` of a dense graph of n >= 1 nodes at `v`: the lengths and, asked, the predecessors as the next answers
    of `stay`; how many paths. The graph stays on the device; of a search come back the nodes of its paths, by which the
    next searches are chosen, and one length a path."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
    else:
        var at = FormAt(n, 0, 0, n * n, n)
        var flags = List[Int32](length=FORM_WORDS, fill=Int32(0))
        flags[FLAG_ONES] = Int32(1 if unweighted else 0)
        var e = _edges_lent(v, dtype, at, 0, 0, 2 * n * n, flags, 0.0)
        var ways = _ways_of_table(e, at, directed, source, sink, most)
        var count = len(ways)
        var lengths = List[UInt64](length=max(count, 1), fill=D64_ZERO)
        for p in range(count):  # small-loop(one word per path)
            lengths[p] = dw(ways[p].length)
        var made = transfer_upload_list[DType.uint64](e.ctx, lengths, len(lengths), len(lengths))
        stay.keep_as[DType.uint64](e.ctx, made, MEMBER_F64, count)
        _ = made^
        if want_pred:
            var before = ways_before(ways, n)
            var cells = transfer_upload_list[DType.int32](e.ctx, before, len(before), max(len(before), 1))
            stay.keep_ids(e.ctx, cells, count * n)
            _ = cells^
        _ = e^
        return count


def ways_before(ways: List[Way], n: Int) -> List[Int32]:
    """The predecessors of each path's nodes, a row a path."""
    var pred = List[Int32](length=len(ways) * n, fill=SP_NO_PRED)
    for p in range(len(ways)):  # small-loop(the paths)
        for k in range(1, len(ways[p].nodes)):
            pred[p * n + ways[p].nodes[k]] = Int32(ways[p].nodes[k - 1])
    return pred^
