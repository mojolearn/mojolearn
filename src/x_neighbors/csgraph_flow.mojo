# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""MAXIMUM FLOW (`scipy.sparse.csgraph.maximum_flow`; lane w780, its parallel form lane w781, 2026-12-23), on whole
capacities held as int64.

THE NETWORK (`FlowNet`): the pattern of A + A^T, each node's neighbours ascending, no diagonal, the capacities of repeated
arcs added up; entry e = (u, v) has the capacity of u -> v, the ROOM left for it, and the place `back[e]` of (v, u). A flow
of f along e takes f from room[e] and gives it to room[back[e]].

A SEARCH is breadth first from the source over the entries with room, in queue order, and stops at the level that meets
the sink. The CPU column runs the queue; a GPU column a level at a time, a node belonging to the entry of least rank in
queue order that reaches it (an atomic integer minimum), so both find the same tree.

  CSG_FLOW_EDMONDS_KARP  Edmonds and Karp's method: one search, one path (the tree's way to the sink), as much flow as its
                         least room, until a search does not reach the sink.
  CSG_FLOW_DINIC         Dinic's method: one search gives the levels, then a blocking flow of the level graph (the entries
                         with room that climb one level), until a search does not reach the sink.

THE BLOCKING FLOW is found by waves (Karzanov 1974 in Tarjan's form, "A simple version of Karzanov's blocking flow
algorithm", 1984), not by one path at a time, because a level's nodes can then work side by side. A wave goes up the levels:
every node takes what the level below pushed to it and pushes it on, in the order of its entries, to the nodes above that are
not blocked; a node left with some is blocked. Then it goes down: every blocked node gives back what it could not pass, in
the order of its entries. The waves end when no node but the sink holds any flow; each wave but the last blocks a node. A
node writes its own entries and their other directions alone, and a level reads what the level before it wrote, so the
nodes of a level are independent; everything is a whole number. Both columns run the same cells (`flow_*_cell`), so they
return the same flow, entry for entry. (Of the many maximum flows a network can have, SciPy's own may be another one.)

No state."""
from std.atomic import Atomic
from std.memory import bitcast
from max.gpu.host import DeviceBuffer, DeviceContext
from core.device_lent import handed_words
from core.host_column import host_items
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.step_phase import step_count_sync
from core.transfer import transfer_download_list, transfer_upload_list
from x_neighbors.csgraph_dev import DevSorter
from x_neighbors.csgraph_run import (
    CSG_TPB, CSG_LVL_UNSET, _DevLevels, _dev_ctx, _dev_scan, _dev_word, _queue_word, _blocks, _gid, _offsets, _I32P, _U32P,
)
from x_neighbors.lent_out import GraphLent

comptime CSG_FLOW_DINIC = 0
comptime CSG_FLOW_EDMONDS_KARP = 1
comptime _I64P = MutPointer[Int64, MutAnyOrigin]
comptime _MOST = Int64(9223372036854775807)
#: the source's entries that one thread adds up
comptime FLOW_PART = 1024
#: the refusals of a capacity (x_neighbors/graph_fn_entry.mojo `_maximum_flow` too)
comptime FLOW_PAST_FLOAT32 = "ValueError: mojolearn maximum_flow: a capacity above 2**24 needs a CSR matrix (another form is read as float32)"
comptime FLOW_NOT_WHOLE = "ValueError: graph capacities must be integers"


struct CsgFlow(Movable):
    """A maximum flow: its value and, over the pattern of A + A^T (columns ascending, no diagonal), the net flow i -> j. Of
    capacities on the device the three arrays are in `stay` (the offsets int64), `size` entries, and the lists empty."""
    var value: Int64
    var indptr: List[Int32]
    var indices: List[Int32]
    var flow: List[Int32]
    var stay: GraphLent
    var size: Int

    def __init__(out self):
        self.stay = GraphLent()
        self.size = 0
        self.value = Int64(0)
        self.indptr = List[Int32]()
        self.indices = List[Int32]()
        self.flow = List[Int32]()


# ---------------------------------------------------------------- the cells (one node each, both columns)


@always_inline
def flow_up_cell[
    oi: Origin, ox: Origin, ob: Origin, ol: Origin, ok: MutOrigin, oe: MutOrigin, og: MutOrigin, om: MutOrigin, //
](
    v: Int, source: Int, sink: Int, last: Int32, first_wave: Bool, indptr: Pointer[Int32, oi], indices: Pointer[Int32, ox],
    back: Pointer[Int32, ob], level: Pointer[Int32, ol], blocked: MutPointer[Int32, ok], excess: MutPointer[Int64, oe],
    room: MutPointer[Int64, og], moved: MutPointer[Int64, om],
):
    """Node v on the way up: it takes what the level below moved to it and moves it on. `moved` holds what this wave put
    on an entry; `last` is the sink's level."""
    var lv = level.unsafe_load(v)
    var lo = Int(indptr.unsafe_load(v))
    var hi = Int(indptr.unsafe_load(v + 1))
    var held: Int64
    if v == source:
        held = _MOST if first_wave else Int64(0)
    else:
        held = excess.unsafe_load(v)
        for e in range(lo, hi):  # v's entries down
            if level.unsafe_load(Int(indices.unsafe_load(e))) == lv - 1:
                held += moved.unsafe_load(Int(back.unsafe_load(e)))
    for e in range(lo, hi):  # v's entries up
        var w = Int(indices.unsafe_load(e))
        if level.unsafe_load(w) != lv + 1:
            continue
        var put = Int64(0)
        if held > 0 and (w == sink or (lv + 1 < last and blocked.unsafe_load(w) == Int32(0))):
            var free = room.unsafe_load(e)
            if free > 0:
                put = min(held, free)
                room.unsafe_store(e, free - put)
                var b = Int(back.unsafe_load(e))
                room.unsafe_store(b, room.unsafe_load(b) + put)
                held -= put
        moved.unsafe_store(e, put)
    if v != source:
        excess.unsafe_store(v, held)
        if held > 0:
            blocked.unsafe_store(v, Int32(1))


@always_inline
def flow_down_cell[
    oi: Origin, ox: Origin, ob: Origin, ol: Origin, ok: Origin, oe: MutOrigin, og: MutOrigin, os: Origin, om: MutOrigin, //
](
    v: Int, last: Int32, indptr: Pointer[Int32, oi], indices: Pointer[Int32, ox], back: Pointer[Int32, ob],
    level: Pointer[Int32, ol], blocked: Pointer[Int32, ok], excess: MutPointer[Int64, oe], room: MutPointer[Int64, og],
    start: Pointer[Int64, os], moved: MutPointer[Int64, om],
) -> Bool:
    """Node v on the way down: it takes what the level above gave back and, when it is blocked, gives back what it holds
    along the entries it came by (`start`: the rooms before the first wave). Whether v holds flow it can still pass."""
    var lv = level.unsafe_load(v)
    var lo = Int(indptr.unsafe_load(v))
    var hi = Int(indptr.unsafe_load(v + 1))
    var held = excess.unsafe_load(v)
    if lv + 1 < last:
        for e in range(lo, hi):  # v's entries up
            if level.unsafe_load(Int(indices.unsafe_load(e))) == lv + 1:
                held += moved.unsafe_load(Int(back.unsafe_load(e)))
    var closed = blocked.unsafe_load(v) != Int32(0)
    for e in range(lo, hi):  # v's entries down
        if level.unsafe_load(Int(indices.unsafe_load(e))) != lv - 1:
            continue
        var put = Int64(0)
        if closed and held > 0:
            var b = Int(back.unsafe_load(e))
            var came = room.unsafe_load(b)
            put = min(held, start.unsafe_load(b) - came)
            room.unsafe_store(b, came + put)
            room.unsafe_store(e, room.unsafe_load(e) - put)
            held -= put
        moved.unsafe_store(e, put)
    excess.unsafe_store(v, held)
    return held > 0


@always_inline
def flow_path_cell[ox: Origin, ob: Origin, op: Origin, og: MutOrigin, //](
    source: Int, sink: Int, indices: Pointer[Int32, ox], back: Pointer[Int32, ob], parent: Pointer[Int32, op],
    room: MutPointer[Int64, og],
):
    """The tree's way from the source to the sink filled by its least room. One path is a chain: one thread walks it."""
    var least = _MOST
    var v = sink
    while v != source:
        var e = Int(parent.unsafe_load(v))
        least = min(least, room.unsafe_load(e))
        v = Int(indices.unsafe_load(Int(back.unsafe_load(e))))
    v = sink
    while v != source:
        var e = Int(parent.unsafe_load(v))
        var b = Int(back.unsafe_load(e))
        room.unsafe_store(e, room.unsafe_load(e) - least)
        room.unsafe_store(b, room.unsafe_load(b) + least)
        v = Int(indices.unsafe_load(b))


@always_inline
def flow_net_cell[oc: MutOrigin, og: MutOrigin, ow: MutOrigin, //](
    e: Int, capacity: MutPointer[Int64, oc], room: MutPointer[Int64, og], flow: MutPointer[Int32, ow]
) -> Bool:
    """The net flow of an entry's direction; whether int32 holds it."""
    var f = capacity.unsafe_load(e) - room.unsafe_load(e)
    flow.unsafe_store(e, Int32(f))
    return f <= Int64(2147483647) and f >= Int64(-2147483648)


def _flow_too_large() raises:
    raise Error("ValueError: mojolearn maximum_flow: a flow between two nodes passes the range of int32")


# ---------------------------------------------------------------- the CPU column


struct _HostNet(Movable):
    """The network (the module note) in host words."""
    var indptr: List[Int32]
    var indices: List[Int32]
    var back: List[Int32]
    var capacity: List[Int64]

    def __init__(out self, n: Int, rows: List[Int32], cols: List[Int32], caps: List[Int64]) raises:
        var m = len(rows)
        # both directions of every arc counted, turned over twice (which sorts), repeats merged
        var cnt = List[Int32](length=n, fill=Int32(0))
        for k in range(m):
            if rows[k] != cols[k]:
                cnt[Int(rows[k])] += 1
                cnt[Int(cols[k])] += 1
        var off = _offsets(cnt, n)
        var total = Int(off[n])
        var to = List[Int32](length=max(total, 1), fill=Int32(0))
        var cap_in = List[Int64](length=max(total, 1), fill=Int64(0))
        var fill = off.copy()
        for k in range(m):  # by tail
            var u = Int(rows[k])
            var v = Int(cols[k])
            if u != v:
                to[Int(fill[u])] = Int32(v)
                cap_in[Int(fill[u])] = caps[k]
                fill[u] += 1
                to[Int(fill[v])] = Int32(u)
                fill[v] += 1
        # turned over: node v's list holds the tails u ascending, with the capacity of u -> v
        var tail = List[Int32](length=max(total, 1), fill=Int32(0))
        var cap_of = List[Int64](length=max(total, 1), fill=Int64(0))
        fill = off.copy()
        for u in range(n):
            for e in range(Int(off[u]), Int(off[u + 1])):
                var v = Int(to[e])
                tail[Int(fill[v])] = Int32(u)
                cap_of[Int(fill[v])] = cap_in[e]
                fill[v] += 1
        # merged: entry (v, u) of the pattern with `cap_back` the capacity u -> v
        var cap_back = List[Int64](capacity=total)
        self.indptr = List[Int32](length=n + 1, fill=Int32(0))
        self.indices = List[Int32](capacity=max(total, 1))
        for v in range(n):
            for e in range(Int(off[v]), Int(off[v + 1])):
                if e == Int(off[v]) or tail[e] != tail[e - 1]:
                    self.indices.append(tail[e])
                    cap_back.append(cap_of[e])
                else:
                    cap_back[len(cap_back) - 1] += cap_of[e]
            self.indptr[v + 1] = Int32(len(self.indices))
        # each entry's other direction: walking the rows in order meets every column's rows in order
        var size = len(self.indices)
        self.back = List[Int32](length=max(size, 1), fill=Int32(0))
        fill = self.indptr.copy()
        for v in range(n):
            for e in range(Int(self.indptr[v]), Int(self.indptr[v + 1])):
                var u = Int(self.indices[e])
                self.back[Int(fill[u])] = Int32(e)
                fill[u] += 1
        self.capacity = List[Int64](capacity=max(size, 1))
        for e in range(size):  # the capacity of entry e's own direction
            self.capacity.append(cap_back[Int(self.back[e])])


def _host_search(
    n: Int, net: _HostNet, room: List[Int64], source: Int, sink: Int, mut queue: List[Int32], mut starts: List[Int],
    mut level: List[Int32], mut parent: List[Int32],
) -> Bool:
    """A search (the module note): the queue, where each level starts in it, each node's level (-1 unmet) and the entry
    that met it; whether the sink was met."""
    for v in range(n):
        level[v] = Int32(-1)
    level[source] = Int32(0)
    queue.clear()
    queue.append(Int32(source))
    starts.clear()
    starts.append(0)
    var at = 0
    while at < len(queue) and level[sink] < 0:  # the levels
        var end = len(queue)
        starts.append(end)
        while at < end:  # serial on one thread: a place in the queue depends on every place before it
            var u = Int(queue[at])
            at += 1
            for e in range(Int(net.indptr[u]), Int(net.indptr[u + 1])):
                var v = Int(net.indices[e])
                if level[v] < 0 and room[e] > 0:
                    level[v] = level[u] + 1
                    parent[v] = Int32(e)
                    queue.append(Int32(v))
    return level[sink] >= 0


def _host_blocking(
    n: Int, net: _HostNet, mut room: List[Int64], queue: List[Int32], starts: List[Int], level: List[Int32], source: Int,
    sink: Int,
) raises:
    """The blocking flow, each level's nodes over the host's cores."""
    var size = len(net.indices)
    var start = room.copy()
    var moved = List[Int64](length=max(size, 1), fill=Int64(0))
    var excess = List[Int64](length=n, fill=Int64(0))
    var blocked = List[Int32](length=n, fill=Int32(0))
    var live = List[Int32](length=1, fill=Int32(0))
    var last = level[sink]
    var pi = net.indptr.unsafe_ptr()
    var px = net.indices.unsafe_ptr()
    var pb = net.back.unsafe_ptr()
    var pl = level.unsafe_ptr()
    var pq = queue.unsafe_ptr()
    var pk = blocked.unsafe_ptr()
    var pe = excess.unsafe_ptr()
    var pr = room.unsafe_ptr()
    var ps = start.unsafe_ptr()
    var pm = moved.unsafe_ptr()
    var pv = live.unsafe_ptr()
    var per = size // n + 1
    var first_wave = True
    while True:  # driver-loop: over the waves (each reads what the one before left)
        for l in range(Int(last)):  # driver-loop: up the levels
            var base = starts[l]

            def up(i: Int) {imm base, imm source, imm sink, imm last, imm first_wave, imm pq, imm pi, imm px, imm pb, imm pl,
                            imm pk, imm pe, imm pr, imm pm}:
                flow_up_cell(Int(pq.unsafe_load(base + i)), source, sink, last, first_wave, pi, px, pb, pl, pk, pe, pr, pm)

            host_items(up, starts[l + 1] - base, 2 * per * (starts[l + 1] - base))
        pv.unsafe_store(0, Int32(0))
        for back in range(Int(last) - 1):  # driver-loop: down the levels
            var l = Int(last) - 1 - back
            var base = starts[l]

            def down(i: Int) {imm base, imm last, imm pq, imm pi, imm px, imm pb, imm pl, imm pk, imm pe, imm pr, imm ps,
                              imm pm, imm pv}:
                if flow_down_cell(Int(pq.unsafe_load(base + i)), last, pi, px, pb, pl, pk, pe, pr, ps, pm):
                    pv.unsafe_store(0, Int32(1))

            host_items(down, starts[l + 1] - base, 2 * per * (starts[l + 1] - base))
        first_wave = False
        if pv.unsafe_load(0) == Int32(0):
            break
    _ = len(start)  # read and written through their addresses by every wave
    _ = len(moved)
    _ = len(excess)
    _ = len(blocked)
    _ = len(live)


def _flow_host(
    n: Int, rows: List[Int32], cols: List[Int32], caps: List[Int64], source: Int, sink: Int, method: Int
) raises -> CsgFlow:
    var net = _HostNet(n, rows, cols, caps)
    var size = len(net.indices)
    var room = net.capacity.copy()
    if size == 0:
        room.append(Int64(0))
    var queue = List[Int32](capacity=n)
    var starts = List[Int]()
    var level = List[Int32](length=n, fill=Int32(-1))
    var parent = List[Int32](length=n, fill=Int32(-1))
    while _host_search(n, net, room, source, sink, queue, starts, level, parent):  # driver-loop: over the searches
        if method == CSG_FLOW_EDMONDS_KARP:
            flow_path_cell(source, sink, net.indices.unsafe_ptr(), net.back.unsafe_ptr(), parent.unsafe_ptr(),
                           room.unsafe_ptr())
        else:
            _host_blocking(n, net, room, queue, starts, level, source, sink)
    var got = CsgFlow()
    got.flow = List[Int32](length=max(size, 1), fill=Int32(0))
    var pc = net.capacity.unsafe_ptr()
    var pr = room.unsafe_ptr()
    var pf = got.flow.unsafe_ptr()
    for e in range(size):  # the net flow of each entry's direction
        if not flow_net_cell(e, pc, pr, pf):
            _flow_too_large()
    _ = len(room)
    if size == 0:
        got.flow.clear()
    got.indptr = net.indptr.copy()
    got.indices = net.indices.copy()
    return got^


# ---------------------------------------------------------------- a GPU column


def flow_pair_kernel(m: Int32, n: Int32, rows: _I32P, cols: _I32P, tails: _U32P, heads: _U32P, keys: _U32P, vals: _U32P):
    """Both directions of every arc; an arc from a node to itself goes behind the last node."""
    var t = _gid()
    if t < 2 * Int(m):
        var k = t if t < Int(m) else t - Int(m)
        var u = rows.unsafe_load(k)
        var v = cols.unsafe_load(k)
        if t >= Int(m):
            u = cols.unsafe_load(k)
            v = rows.unsafe_load(k)
        tails.unsafe_store(t, UInt32(n) if u == v else UInt32(u))
        heads.unsafe_store(t, UInt32(v))
        keys.unsafe_store(t, UInt32(v))
        vals.unsafe_store(t, UInt32(t))


def flow_key_kernel(count: Int32, word: _U32P, keys: _U32P, vals: _U32P):
    var t = _gid()
    if t < Int(count):
        keys.unsafe_store(t, word.unsafe_load(Int(vals.unsafe_load(t))))


def flow_new_kernel(count: Int32, n: Int32, heads: _U32P, keys: _U32P, vals: _U32P, fresh: _I32P):
    """1 for the first of the sorted arcs between the same two nodes. `keys` holds the sorted tails."""
    var t = _gid()
    if t < Int(count):
        var u = keys.unsafe_load(t)
        var is_new = u < UInt32(n)
        if is_new and t > 0 and keys.unsafe_load(t - 1) == u:
            is_new = heads.unsafe_load(Int(vals.unsafe_load(t - 1))) != heads.unsafe_load(Int(vals.unsafe_load(t)))
        fresh.unsafe_store(t, Int32(1) if is_new else Int32(0))


def flow_entry_kernel(
    count: Int32, n: Int32, size: Int32, heads: _U32P, keys: _U32P, vals: _U32P, fresh: _I32P, at: _I32P, indices: _I32P,
    tail: _I32P, first: _I32P, rowcount: _I32P,
):
    """The entries: where each one's arcs begin, its two nodes, and how many each node has."""
    var t = _gid()
    if t < Int(count):
        var u = keys.unsafe_load(t)
        if u >= UInt32(n):
            _ = Atomic.min(first.unsafe_offset(Int(size)), Int32(t))
        elif fresh.unsafe_load(t) != Int32(0):
            var e = Int(at.unsafe_load(t))
            first.unsafe_store(e, Int32(t))
            tail.unsafe_store(e, Int32(u))
            indices.unsafe_store(e, Int32(heads.unsafe_load(Int(vals.unsafe_load(t)))))
            _ = Atomic.fetch_add(rowcount.unsafe_offset(Int(u)), Int32(1))


def flow_capacity_kernel(
    size: Int32, m: Int32, first: _I32P, vals: _U32P, caps: _I64P, indptr: _I32P, indices: _I32P, tail: _I32P, back: _I32P,
    capacity: _I64P, room: _I64P,
):
    """An entry's capacity (its arcs' own, added up) and the place of its other direction, by bisection."""
    var e = _gid()
    if e < Int(size):
        var total = Int64(0)
        for t in range(Int(first.unsafe_load(e)), Int(first.unsafe_load(e + 1))):  # the arcs between the two nodes
            var k = Int(vals.unsafe_load(t))
            if k < Int(m):
                total += caps.unsafe_load(k)
        capacity.unsafe_store(e, total)
        room.unsafe_store(e, total)
        var u = tail.unsafe_load(e)
        var v = Int(indices.unsafe_load(e))
        var lo = Int(indptr.unsafe_load(v))
        var hi = Int(indptr.unsafe_load(v + 1))
        while lo < hi:
            var middle = (lo + hi) // 2
            if indices.unsafe_load(middle) < u:
                lo = middle + 1
            else:
                hi = middle
        back.unsafe_store(e, Int32(lo))


def flow_begin_kernel(n: Int32, source: Int32, level: _I32P, claim: _I32P, excess: _I64P, blocked: _I32P):
    var v = _gid()
    if v < Int(n):
        level.unsafe_store(v, Int32(0) if v == Int(source) else Int32(-1))
        claim.unsafe_store(v, Int32(0) if v == Int(source) else CSG_LVL_UNSET)
        excess.unsafe_store(v, Int64(0))
        blocked.unsafe_store(v, Int32(0))


def flow_count_kernel(queue: _I32P, lo: Int32, fc: Int32, indptr: _I32P, cnt: _I32P):
    var i = _gid()
    if i < Int(fc):
        var u = Int(queue.unsafe_load(Int(lo) + i))
        cnt.unsafe_store(i, indptr.unsafe_load(u + 1) - indptr.unsafe_load(u))


def flow_claim_kernel(
    queue: _I32P, lo: Int32, fc: Int32, base: Int32, indptr: _I32P, indices: _I32P, room: _I64P, off: _I32P, claim: _I32P,
):
    """Each entry of the level with room offers its rank (every entry ranked in queue order, over all levels) to the node
    it leads to; a node met before holds a lower rank and keeps it."""
    var i = _gid()
    if i < Int(fc):
        var u = Int(queue.unsafe_load(Int(lo) + i))
        var r = base + off.unsafe_load(i)
        for e in range(Int(indptr.unsafe_load(u)), Int(indptr.unsafe_load(u + 1))):  # u's entries
            if room.unsafe_load(e) > 0:
                _ = Atomic.min(claim.unsafe_offset(Int(indices.unsafe_load(e))), r)
            r += 1


def flow_won_kernel(
    queue: _I32P, lo: Int32, fc: Int32, base: Int32, indptr: _I32P, indices: _I32P, off: _I32P, claim: _I32P, cnt: _I32P,
):
    var i = _gid()
    if i < Int(fc):
        var u = Int(queue.unsafe_load(Int(lo) + i))
        var r = base + off.unsafe_load(i)
        var c = Int32(0)
        for e in range(Int(indptr.unsafe_load(u)), Int(indptr.unsafe_load(u + 1))):  # u's entries
            if claim.unsafe_load(Int(indices.unsafe_load(e))) == r:
                c += 1
            r += 1
        cnt.unsafe_store(i, c)


def flow_meet_kernel(
    queue: _I32P, lo: Int32, fc: Int32, base: Int32, indptr: _I32P, indices: _I32P, off: _I32P, claim: _I32P, won: _I32P,
    level: _I32P, parent: _I32P,
):
    """The nodes the level meets, at the end of the queue in the order of the entries that met them."""
    var i = _gid()
    if i < Int(fc):
        var u = Int(queue.unsafe_load(Int(lo) + i))
        var r = base + off.unsafe_load(i)
        var at = Int(lo) + Int(fc) + Int(won.unsafe_load(i))
        for e in range(Int(indptr.unsafe_load(u)), Int(indptr.unsafe_load(u + 1))):  # u's entries
            var v = Int(indices.unsafe_load(e))
            if claim.unsafe_load(v) == r:
                queue.unsafe_store(at, Int32(v))
                level.unsafe_store(v, level.unsafe_load(u) + 1)
                parent.unsafe_store(v, Int32(e))
                at += 1
            r += 1


def flow_up_kernel(
    queue: _I32P, lo: Int32, fc: Int32, source: Int32, sink: Int32, last: Int32, first_wave: Int32, indptr: _I32P,
    indices: _I32P, back: _I32P, level: _I32P, blocked: _I32P, excess: _I64P, room: _I64P, moved: _I64P,
):
    var i = _gid()
    if i < Int(fc):
        flow_up_cell(Int(queue.unsafe_load(Int(lo) + i)), Int(source), Int(sink), last, first_wave != 0, indptr, indices,
                     back, level, blocked, excess, room, moved)


def flow_down_kernel(
    queue: _I32P, lo: Int32, fc: Int32, last: Int32, indptr: _I32P, indices: _I32P, back: _I32P, level: _I32P,
    blocked: _I32P, excess: _I64P, room: _I64P, start: _I64P, moved: _I64P, live: _I32P,
):
    var i = _gid()
    if i < Int(fc):
        if flow_down_cell(Int(queue.unsafe_load(Int(lo) + i)), last, indptr, indices, back, level, blocked, excess, room,
                          start, moved):
            live.unsafe_store(0, Int32(1))


def flow_path_kernel(source: Int32, sink: Int32, indices: _I32P, back: _I32P, parent: _I32P, room: _I64P):
    if _gid() == 0:
        flow_path_cell(Int(source), Int(sink), indices, back, parent, room)


def flow_net_kernel(size: Int32, capacity: _I64P, room: _I64P, flow: _I32P, over: _I32P):
    var e = _gid()
    if e < Int(size) and not flow_net_cell(e, capacity, room, flow):
        over.unsafe_store(0, Int32(1))


@always_inline
def _dense_capacity[WHOLE: Bool](w: UInt32) -> Int32:
    """The whole number of a capacity's word, an int32 (WHOLE) or a float32."""
    comptime if WHOLE:
        return bitcast[DType.int32](w)
    else:
        return Int32(bitcast[DType.float32](w))


@always_inline
def _dense_arc[WHOLE: Bool](w: UInt32) -> Bool:
    """Whether a capacity's word is not 0 (a float32's -0 is)."""
    comptime if WHOLE:
        return w != 0
    else:
        return (w & UInt32(0x7FFFFFFF)) != 0


def flow_dense_count_kernel[WHOLE: Bool](dense: _U32P, n: Int32, cnt: _I32P, bad: _I32P):
    """A row of dense float32, or (WHOLE) int32, capacities: its entries that are not 0, or the row and what is wrong with the first
    bad one (4 times the row, and 1: past 2^24, 2: no whole number), the least over the rows."""
    var u = _gid()
    if u < Int(n):
        var c = Int32(0)
        for v in range(Int(n)):  # row u
            var w = dense.unsafe_load(u * Int(n) + v)
            if not _dense_arc[WHOLE](w):
                continue
            c += 1
            var wrong = Int32(0)
            comptime if WHOLE:
                var whole = _dense_capacity[WHOLE](w)
                if whole > Int32(16777216) or whole < Int32(-16777216):  # past 2^24, as the host's float32 reading refuses it
                    wrong = 1
            else:
                var size = w & UInt32(0x7FFFFFFF)
                if size > UInt32(0x7F800000) or size < UInt32(0x3F800000):  # a NaN, or below 1
                    wrong = 2
                elif size > UInt32(0x4B800000):  # past 2^24
                    wrong = 1
                elif Float32(Int32(bitcast[DType.float32](w))) != bitcast[DType.float32](w):
                    wrong = 2
            if wrong != 0:
                _ = Atomic.min(bad, Int32(4 * u) + wrong)
                break
        cnt.unsafe_store(u, c)


def flow_dense_fill_kernel[WHOLE: Bool](dense: _U32P, n: Int32, off: _I32P, rows: _I32P, cols: _I32P, caps: _I64P):
    """The row's arcs from its offset on, ascending."""
    var u = _gid()
    if u < Int(n):
        var at = Int(off.unsafe_load(u))
        for v in range(Int(n)):  # row u
            var w = dense.unsafe_load(u * Int(n) + v)
            if _dense_arc[WHOLE](w):
                rows.unsafe_store(at, Int32(u))
                cols.unsafe_store(at, Int32(v))
                caps.unsafe_store(at, Int64(_dense_capacity[WHOLE](w)))
                at += 1


def flow_leaves_kernel(source: Int32, indptr: _I32P, flow: _I32P, parts: _I64P, count: Int32):
    """What leaves the source by FLOW_PART of its entries a thread."""
    var t = _gid()
    if t < Int(count):
        var lo = Int(indptr.unsafe_load(Int(source))) + t * FLOW_PART
        var total = Int64(0)
        for e in range(lo, min(lo + FLOW_PART, Int(indptr.unsafe_load(Int(source) + 1)))):  # the part's entries
            total += Int64(flow.unsafe_load(e))
        parts.unsafe_store(t, total)


def _flow_device(
    n: Int, rows: List[Int32], cols: List[Int32], caps: List[Int64], source: Int, sink: Int, method: Int
) raises -> CsgFlow:
    var m = len(rows)
    if m == 0:
        var none = CsgFlow()
        none.indptr = List[Int32](length=n + 1, fill=Int32(0))
        return none^
    _flow_room_check(m)
    var ctx = _dev_ctx()
    var drows = transfer_upload_list[DType.int32](ctx, rows, m, m)
    var dcols = transfer_upload_list[DType.int32](ctx, cols, m, m)
    var dcaps = transfer_upload_list[DType.int64](ctx, caps, m, m)
    return _flow_on_device(ctx, n, m, drows^, dcols^, dcaps^, source, sink, method, False)


def _flow_room_check(m: Int) raises:
    if 2 * m > 2147483646:
        raise Error("ValueError: mojolearn: the graph has more than 2**31 - 1 entries after its expansion")


def _flow_on_device(
    ctx: DeviceContext, n: Int, m: Int, var drows: DeviceBuffer[DType.int32], var dcols: DeviceBuffer[DType.int32],
    var dcaps: DeviceBuffer[DType.int64], source: Int, sink: Int, method: Int, stays: Bool,
) raises -> CsgFlow:
    """The flow of m >= 1 arcs that lie on the device; with `stays` its three arrays are left in `CsgFlow.stay` and its
    value is added up there."""
    var got = CsgFlow()
    # ---- the network
    var both = 2 * m
    var tails = ctx.enqueue_create_buffer[DType.uint32](both)
    var heads = ctx.enqueue_create_buffer[DType.uint32](both)
    var keys = ctx.enqueue_create_buffer[DType.uint32](both)
    var vals = ctx.enqueue_create_buffer[DType.uint32](both)
    var fresh = ctx.enqueue_create_buffer[DType.int32](both)
    var sorter = DevSorter(ctx, both)
    ctx.enqueue_function[flow_pair_kernel](
        Int32(m), Int32(n), drows.unsafe_ptr(), dcols.unsafe_ptr(), tails.unsafe_ptr(), heads.unsafe_ptr(),
        keys.unsafe_ptr(), vals.unsafe_ptr(), grid_dim=_blocks(both), block_dim=CSG_TPB)
    sorter.sort(ctx, both, keys, vals)  # by head, then (stable) by tail
    ctx.enqueue_function[flow_key_kernel](Int32(both), tails.unsafe_ptr(), keys.unsafe_ptr(), vals.unsafe_ptr(),
                                          grid_dim=_blocks(both), block_dim=CSG_TPB)
    sorter.sort(ctx, both, keys, vals)
    ctx.enqueue_function[flow_new_kernel](Int32(both), Int32(n), heads.unsafe_ptr(), keys.unsafe_ptr(), vals.unsafe_ptr(),
                                          fresh.unsafe_ptr(), grid_dim=_blocks(both), block_dim=CSG_TPB)
    var at = _dev_scan(ctx, fresh, both)
    var size = _dev_word(ctx, at, both)
    var cap = max(size, 1)
    var indices = ctx.enqueue_create_buffer[DType.int32](cap)
    var tail = ctx.enqueue_create_buffer[DType.int32](cap)
    var first = ctx.enqueue_create_buffer[DType.int32](size + 1)
    var cnt = ctx.enqueue_create_buffer[DType.int32](n)
    ctx.enqueue_memset(first, Int32(both))
    ctx.enqueue_memset(cnt, Int32(0))
    ctx.enqueue_function[flow_entry_kernel](
        Int32(both), Int32(n), Int32(size), heads.unsafe_ptr(), keys.unsafe_ptr(), vals.unsafe_ptr(), fresh.unsafe_ptr(),
        at.unsafe_ptr(), indices.unsafe_ptr(), tail.unsafe_ptr(), first.unsafe_ptr(), cnt.unsafe_ptr(),
        grid_dim=_blocks(both), block_dim=CSG_TPB)
    var indptr = _dev_scan(ctx, cnt, n)
    var back = ctx.enqueue_create_buffer[DType.int32](cap)
    var capacity = ctx.enqueue_create_buffer[DType.int64](cap)
    var room = ctx.enqueue_create_buffer[DType.int64](cap)
    ctx.enqueue_function[flow_capacity_kernel](
        Int32(size), Int32(m), first.unsafe_ptr(), vals.unsafe_ptr(), dcaps.unsafe_ptr(), indptr.unsafe_ptr(),
        indices.unsafe_ptr(), tail.unsafe_ptr(), back.unsafe_ptr(), capacity.unsafe_ptr(), room.unsafe_ptr(),
        grid_dim=_blocks(size), block_dim=CSG_TPB)
    ctx.synchronize()
    _ = drows^
    _ = dcols^
    _ = dcaps^
    _ = tails^
    _ = heads^
    _ = keys^
    _ = vals^
    _ = fresh^
    _ = sorter^
    _ = at^
    _ = tail^
    _ = first^
    # ---- the searches
    var queue = ctx.enqueue_create_buffer[DType.int32](n)
    var level = ctx.enqueue_create_buffer[DType.int32](n)
    var parent = ctx.enqueue_create_buffer[DType.int32](n)
    var claim = ctx.enqueue_create_buffer[DType.int32](n)
    var blocked = ctx.enqueue_create_buffer[DType.int32](n)
    var excess = ctx.enqueue_create_buffer[DType.int64](n)
    var start = ctx.enqueue_create_buffer[DType.int64](cap)
    var moved = ctx.enqueue_create_buffer[DType.int64](cap)
    var word = ctx.enqueue_create_buffer[DType.int32](1)
    var head = queue.create_sub_buffer[DType.int32](0, 1)
    ctx.enqueue_memset(head, Int32(source))
    var levels = _DevLevels(ctx, n)
    var got_words = List[Int32](length=3, fill=Int32(0))  # a level's entries, the nodes it meets, the sink's level
    while True:  # driver-loop: over the searches (each reads the rooms the flow before it left)
        ctx.enqueue_function[flow_begin_kernel](Int32(n), Int32(source), level.unsafe_ptr(), claim.unsafe_ptr(),
                                                excess.unsafe_ptr(), blocked.unsafe_ptr(), grid_dim=_blocks(n),
                                                block_dim=CSG_TPB)
        var starts: List[Int] = [0]
        var lo = 0
        var fc = 1
        var base = 1
        var last = -1
        while fc > 0 and last < 0:  # driver-loop: over the levels (three words read per level, one wait)
            starts.append(lo + fc)
            ctx.enqueue_function[flow_count_kernel](queue.unsafe_ptr(), Int32(lo), Int32(fc), indptr.unsafe_ptr(),
                                                    cnt.unsafe_ptr(), grid_dim=_blocks(fc), block_dim=CSG_TPB)
            levels.rank_arcs(ctx, cnt, fc)
            ctx.enqueue_function[flow_claim_kernel](
                queue.unsafe_ptr(), Int32(lo), Int32(fc), Int32(base), indptr.unsafe_ptr(), indices.unsafe_ptr(),
                room.unsafe_ptr(), levels.off.unsafe_ptr(), claim.unsafe_ptr(), grid_dim=_blocks(fc), block_dim=CSG_TPB)
            ctx.enqueue_function[flow_won_kernel](
                queue.unsafe_ptr(), Int32(lo), Int32(fc), Int32(base), indptr.unsafe_ptr(), indices.unsafe_ptr(),
                levels.off.unsafe_ptr(), claim.unsafe_ptr(), cnt.unsafe_ptr(), grid_dim=_blocks(fc), block_dim=CSG_TPB)
            levels.rank_met(ctx, cnt, fc)
            ctx.enqueue_function[flow_meet_kernel](
                queue.unsafe_ptr(), Int32(lo), Int32(fc), Int32(base), indptr.unsafe_ptr(), indices.unsafe_ptr(),
                levels.off.unsafe_ptr(), claim.unsafe_ptr(), levels.won.unsafe_ptr(), level.unsafe_ptr(),
                parent.unsafe_ptr(), grid_dim=_blocks(fc), block_dim=CSG_TPB)
            _queue_word(ctx, levels.off, fc, got_words, 0)
            _queue_word(ctx, levels.won, fc, got_words, 1)
            _queue_word(ctx, level, sink, got_words, 2)
            step_count_sync()
            ctx.synchronize()
            last = Int(got_words[2])
            lo += fc
            fc = Int(got_words[1])
            base += Int(got_words[0])
        if last < 0:
            break
        if method == CSG_FLOW_EDMONDS_KARP:
            ctx.enqueue_function[flow_path_kernel](Int32(source), Int32(sink), indices.unsafe_ptr(), back.unsafe_ptr(),
                                                   parent.unsafe_ptr(), room.unsafe_ptr(), grid_dim=1, block_dim=1)
            continue
        ctx.enqueue_copy(dst_buf=start, src_buf=room)
        ctx.enqueue_memset(moved, Int64(0))
        var first_wave = Int32(1)
        while True:  # driver-loop: over the waves (one word read per wave)
            for l in range(last):  # driver-loop: up the levels
                var width = starts[l + 1] - starts[l]
                ctx.enqueue_function[flow_up_kernel](
                    queue.unsafe_ptr(), Int32(starts[l]), Int32(width), Int32(source), Int32(sink), Int32(last), first_wave,
                    indptr.unsafe_ptr(), indices.unsafe_ptr(), back.unsafe_ptr(), level.unsafe_ptr(), blocked.unsafe_ptr(),
                    excess.unsafe_ptr(), room.unsafe_ptr(), moved.unsafe_ptr(), grid_dim=_blocks(width), block_dim=CSG_TPB)
            ctx.enqueue_memset(word, Int32(0))
            for down in range(last - 1):  # driver-loop: down the levels
                var l = last - 1 - down
                var width = starts[l + 1] - starts[l]
                ctx.enqueue_function[flow_down_kernel](
                    queue.unsafe_ptr(), Int32(starts[l]), Int32(width), Int32(last), indptr.unsafe_ptr(),
                    indices.unsafe_ptr(), back.unsafe_ptr(), level.unsafe_ptr(), blocked.unsafe_ptr(), excess.unsafe_ptr(),
                    room.unsafe_ptr(), start.unsafe_ptr(), moved.unsafe_ptr(), word.unsafe_ptr(), grid_dim=_blocks(width),
                    block_dim=CSG_TPB)
            first_wave = Int32(0)
            if _dev_word(ctx, word, 0) == 0:
                break
    _ = len(got_words)
    # ---- the answer
    var flow = ctx.enqueue_create_buffer[DType.int32](cap)
    ctx.enqueue_memset(word, Int32(0))
    ctx.enqueue_function[flow_net_kernel](Int32(size), capacity.unsafe_ptr(), room.unsafe_ptr(), flow.unsafe_ptr(),
                                          word.unsafe_ptr(), grid_dim=_blocks(size), block_dim=CSG_TPB)
    var over = _dev_word(ctx, word, 0) != 0
    if stays:
        var count = (n + FLOW_PART - 1) // FLOW_PART  # (a node has fewer than n entries)
        var parts = ctx.enqueue_create_buffer[DType.int64](count)
        ctx.enqueue_function[flow_leaves_kernel](Int32(source), indptr.unsafe_ptr(), flow.unsafe_ptr(), parts.unsafe_ptr(),
                                                 Int32(count), grid_dim=_blocks(count), block_dim=CSG_TPB)
        var sums = transfer_download_list[DType.int64](ctx, parts, count)
        _ = parts^
        for t in range(count):  # the parts, one word per FLOW_PART nodes
            got.value += sums[t]
        got.size = size
        got.stay.keep_wide(ctx, indptr, n + 1)
        got.stay.keep_ids(ctx, indices, size)
        got.stay.keep_ids(ctx, flow, size)
    else:
        got.indptr = transfer_download_list[DType.int32](ctx, indptr, n + 1)
        got.indices = transfer_download_list[DType.int32](ctx, indices, size)
        got.flow = transfer_download_list[DType.int32](ctx, flow, size)
    ctx.synchronize()
    _ = levels^
    _ = head^
    _ = cnt^
    _ = indptr^
    _ = indices^
    _ = back^
    _ = capacity^
    _ = room^
    _ = queue^
    _ = level^
    _ = parent^
    _ = claim^
    _ = blocked^
    _ = excess^
    _ = start^
    _ = moved^
    _ = word^
    _ = flow^
    if over:
        _flow_too_large()
    return got^


def csg_maximum_flow_lent[WHOLE: Bool](word: Int, n: Int, source: Int, sink: Int, method: Int) raises -> CsgFlow:
    """`csg_maximum_flow` of a dense n x n float32 or (WHOLE) int32 matrix of capacities on the device, given by its hand-off word: its arcs
    are listed there, and the flow stays there (`CsgFlow.stay`). A capacity that is no whole number up to 2^24 is
    refused."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
    else:
        var ctx = _dev_ctx()
        var given = handed_words[DType.uint32](ctx, word, n * n)
        var cnt = ctx.enqueue_create_buffer[DType.int32](n)
        var bad = ctx.enqueue_create_buffer[DType.int32](1)
        ctx.enqueue_memset(bad, CSG_LVL_UNSET)
        ctx.enqueue_function[flow_dense_count_kernel[WHOLE]](given.unsafe_ptr(), Int32(n), cnt.unsafe_ptr(), bad.unsafe_ptr(),
                                                      grid_dim=_blocks(n), block_dim=CSG_TPB)
        var wrong = _dev_word(ctx, bad, 0)
        if wrong != Int(CSG_LVL_UNSET):
            if wrong % 4 == 1:
                raise Error(FLOW_PAST_FLOAT32)
            raise Error(FLOW_NOT_WHOLE)
        var off = _dev_scan(ctx, cnt, n)
        var m = _dev_word(ctx, off, n)
        if m == 0:
            var none = CsgFlow()
            none.stay.keep_wide(ctx, off, n + 1)  # (every offset is 0)
            none.stay.keep_ids(ctx, cnt, 0)
            none.stay.keep_ids(ctx, cnt, 0)
            _ = off^
            _ = cnt^
            _ = given^
            _ = bad^
            return none^
        _flow_room_check(m)
        var rows = ctx.enqueue_create_buffer[DType.int32](m)
        var cols = ctx.enqueue_create_buffer[DType.int32](m)
        var caps = ctx.enqueue_create_buffer[DType.int64](m)
        ctx.enqueue_function[flow_dense_fill_kernel[WHOLE]](
            given.unsafe_ptr(), Int32(n), off.unsafe_ptr(), rows.unsafe_ptr(), cols.unsafe_ptr(), caps.unsafe_ptr(),
            grid_dim=_blocks(n), block_dim=CSG_TPB)
        ctx.synchronize()
        _ = given^
        _ = cnt^
        _ = off^
        _ = bad^
        return _flow_on_device(ctx, n, m, rows^, cols^, caps^, source, sink, method, True)


def csg_maximum_flow(n: Int, rows: List[Int32], cols: List[Int32], caps: List[Int64], source: Int, sink: Int,
                     method: Int) raises -> CsgFlow:
    """`scipy.sparse.csgraph.maximum_flow`: the arcs rows[k] -> cols[k] with whole capacities (several between the same
    nodes add up), by the method named (CSG_FLOW_*, the module note)."""
    var got: CsgFlow
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        got = _flow_host(n, rows, cols, caps, source, sink, method)
    else:
        got = _flow_device(n, rows, cols, caps, source, sink, method)
    for e in range(Int(got.indptr[source]), Int(got.indptr[source + 1])):  # what leaves the source (one row)
        got.value += Int64(got.flow[e])
    return got^
