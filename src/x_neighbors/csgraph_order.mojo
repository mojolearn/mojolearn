# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""CUTHILL AND McKEE'S ORDER, REVERSED (`scipy.sparse.csgraph.reverse_cuthill_mckee`; lane w780, its device form lane w781,
2026-12-23), on the graph and the arcs of x_neighbors/csgraph_run.mojo.

THE ORDER. From the unplaced node of lowest degree, a queue: each placed node's unplaced neighbours in the order of their
degree; when the queue is empty, from the next unplaced node of lowest degree; the whole order reversed. Every tie takes
the lower node, or among one node's neighbours the one its row holds first. So the order is one permutation, whatever
computes it.

THE CPU COLUMN runs that queue. A GPU COLUMN places a level at a time:
  * the pieces of the graph do not touch, so the queues of all of them run side by side, each from its lowest node of the
    degree order, and a stable sort by the piece brings them behind each other at the end. The pieces are found by joining
    labels (each label a place in the degree order, the least one of a piece wins). With symmetric_mode and a matrix that
    is not symmetric after all, a queue may leave nodes of its piece; those start the next round;
  * a level's arcs are ranked in queue order; a node belongs to the arc of least rank that reaches it (an atomic integer
    minimum), so to the node of the queue that would have met it first;
  * a node's own neighbours are ordered by degree where they stand, or, when a node has more than RCM_SMALL of them, the
    level is sorted by two stable sorts (the degree, then the node).
Every word is an integer and every minimum has one answer, so both columns give the same permutation. No state."""
from std.atomic import Atomic
from max.gpu.host import DeviceBuffer, DeviceContext
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.step_phase import step_count_sync
from core.transfer import transfer_download_list
from x_neighbors.csgraph_dev import DevSorter
from x_neighbors.csgraph_run import (
    CsgGraph, CSG_TPB, CSG_LVL_UNSET, _DevGraph, _DevArcs, _DevLevels, _dev_ctx, _dev_scan, _dev_word, _next_rounds, _queue_word, _blocks,
    _gid, _I32P, _U32P,
)
from x_neighbors.csgraph_more import csg_arcs_on_host
from x_neighbors.lent_out import GraphLent

#: the neighbours one thread puts in order by insertion; more are sorted with their level
comptime RCM_SMALL = 32


def csg_reverse_cuthill_mckee(g: CsgGraph, symmetric: Bool, mut stay: GraphLent) raises -> List[Int32]:
    """`scipy.sparse.csgraph.reverse_cuthill_mckee(graph, symmetric_mode)` (the module note). The neighbours are those of
    A + A^T (`symmetric`: of A as stored), a node's degree counts them, and a stored diagonal entry twice, as SciPy
    counts. The order of a matrix lent on the device (`CsgGraph.dense`) is left in `stay`, and the list is empty."""
    if g.n == 0:
        return List[Int32]()
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return _rcm_host(g, symmetric)
    else:
        return _rcm_device(g, symmetric, stay)


def _rcm_host(g: CsgGraph, symmetric: Bool) raises -> List[Int32]:
    """The queue, on one thread: each place depends on every place before it."""
    var n = g.n
    var rp = List[Int32]()
    var adj = List[Int32]()
    csg_arcs_on_host(g, symmetric, rp, adj)
    var ptr = List[Int32](length=n + 1, fill=Int32(0))
    var nbr = List[Int32](capacity=len(adj))
    if symmetric:
        ptr = rp.copy()
        nbr = adj.copy()
    else:
        # the arcs hold both directions, so turning them over sorts every node's neighbours; a repeat is dropped
        var fill = rp.copy()
        var turned = List[Int32](length=max(len(adj), 1), fill=Int32(0))
        for u in range(n):  # ascending: each list fills in ascending order
            for e in range(Int(rp[u]), Int(rp[u + 1])):
                var v = Int(adj[e])
                turned[Int(fill[v])] = Int32(u)
                fill[v] += 1
        for v in range(n):  # the repeats dropped
            for e in range(Int(rp[v]), Int(rp[v + 1])):
                if e == Int(rp[v]) or turned[e] != turned[e - 1]:
                    nbr.append(turned[e])
            ptr[v + 1] = Int32(len(nbr))
    var ip = g.starts()
    var ix = g.columns()
    var degree = List[Int](capacity=n)
    var most = 0
    for v in range(n):  # the degrees
        var c = Int(rcm_degree(v, Int(ptr[v + 1]) - Int(ptr[v]), ip, ix))
        degree.append(c)
        most = max(most, c)
    # the nodes by degree, a tie by number (a counting sort)
    var first = List[Int](length=most + 2, fill=0)
    for v in range(n):
        first[degree[v] + 1] += 1
    for c in range(most + 1):
        first[c + 1] += first[c]
    var by_degree = List[Int32](length=max(n, 1), fill=Int32(0))
    for v in range(n):
        by_degree[first[degree[v]]] = Int32(v)
        first[degree[v]] += 1
    var placed = List[Bool](length=n, fill=False)
    var order = List[Int32](capacity=n)
    var at = 0
    for q in range(n):  # the pieces of the graph, each from its lowest degree
        var seed = Int(by_degree[q])
        if placed[seed]:
            continue
        placed[seed] = True
        order.append(Int32(seed))
        while at < len(order):
            var u = Int(order[at])
            at += 1
            var begin = len(order)
            for e in range(Int(ptr[u]), Int(ptr[u + 1])):  # u's neighbours
                var v = Int(nbr[e])
                if placed[v]:
                    continue
                placed[v] = True
                order.append(Int32(v))
                var k = len(order) - 1  # into its place by degree (an equal one stays before it)
                while k > begin and degree[Int(order[k - 1])] > degree[v]:
                    order[k] = order[k - 1]
                    k -= 1
                order[k] = Int32(v)
    var turned_order = List[Int32](capacity=n)
    for q in range(n):  # the order reversed
        turned_order.append(order[n - 1 - q])
    return turned_order^


# ---------------------------------------------------------------- the cells


@always_inline
def rcm_degree(v: Int, neighbours: Int, indptr: _I32P, indices: _I32P) -> Int32:
    """A node's degree as SciPy counts it: its neighbours, and 2 for a stored diagonal entry."""
    for e in range(Int(indptr.unsafe_load(v)), Int(indptr.unsafe_load(v + 1))):  # row v
        if Int(indices.unsafe_load(e)) == v:
            return Int32(neighbours + 2)
    return Int32(neighbours)


def rcm_turn_kernel(n: Int32, rp: _I32P, adj: _I32P, keys: _U32P, vals: _U32P):
    """Each arc under the node it leads to, with the node it leaves."""
    var u = _gid()
    if u < Int(n):
        for e in range(Int(rp.unsafe_load(u)), Int(rp.unsafe_load(u + 1))):  # u's arcs
            keys.unsafe_store(e, UInt32(adj.unsafe_load(e)))
            vals.unsafe_store(e, UInt32(u))


def rcm_new_kernel(m: Int32, rp: _I32P, keys: _U32P, vals: _U32P, new: _I32P):
    """1 for the first of equal neighbours of a node."""
    var e = _gid()
    if e < Int(m):
        var again = e != Int(rp.unsafe_load(Int(keys.unsafe_load(e)))) and vals.unsafe_load(e) == vals.unsafe_load(e - 1)
        new.unsafe_store(e, Int32(0) if again else Int32(1))


def rcm_pack_kernel(m: Int32, vals: _U32P, new: _I32P, at: _I32P, nbr: _I32P):
    var e = _gid()
    if e < Int(m) and new.unsafe_load(e) != Int32(0):
        nbr.unsafe_store(Int(at.unsafe_load(e)), Int32(vals.unsafe_load(e)))


def rcm_starts_kernel(n: Int32, rp: _I32P, at: _I32P, ptr: _I32P):
    """The packed lists' offsets."""
    var v = _gid()
    if v <= Int(n):
        ptr.unsafe_store(v, at.unsafe_load(Int(rp.unsafe_load(v))))


def rcm_degree_kernel(n: Int32, ptr: _I32P, indptr: _I32P, indices: _I32P, degree: _I32P, keys: _U32P, vals: _U32P):
    var v = _gid()
    if v < Int(n):
        var d = rcm_degree(v, Int(ptr.unsafe_load(v + 1) - ptr.unsafe_load(v)), indptr, indices)
        degree.unsafe_store(v, d)
        keys.unsafe_store(v, UInt32(d))
        vals.unsafe_store(v, UInt32(v))


def rcm_rank_kernel(n: Int32, vals: _U32P, by: _I32P, rank: _I32P, label: _I32P):
    """The degree order `by` and each node's place in it; every place its own label."""
    var r = _gid()
    if r < Int(n):
        var v = Int32(vals.unsafe_load(r))
        by.unsafe_store(r, v)
        rank.unsafe_store(Int(v), Int32(r))
        label.unsafe_store(r, Int32(r))


def rcm_join_kernel(n: Int32, ptr: _I32P, nbr: _I32P, rank: _I32P, label: _I32P, moved: _I32P):
    """The labels at the ends of each arc joined: the higher one's label falls to the lower."""
    var v = _gid()
    if v < Int(n):
        var mine = label.unsafe_load(Int(rank.unsafe_load(v)))
        for e in range(Int(ptr.unsafe_load(v)), Int(ptr.unsafe_load(v + 1))):  # v's neighbours
            var other = label.unsafe_load(Int(rank.unsafe_load(Int(nbr.unsafe_load(e)))))
            if other != mine:
                _ = Atomic.min(label.unsafe_offset(Int(max(mine, other))), min(mine, other))
                moved.unsafe_store(0, Int32(1))


def rcm_follow_kernel(n: Int32, label: _I32P):
    """Each label the end of its chain (a label never exceeds its place, so the chain descends)."""
    var r = _gid()
    if r < Int(n):
        var x = label.unsafe_load(r)
        while True:
            var next = label.unsafe_load(Int(x))
            if next == x:
                break
            x = next
        label.unsafe_store(r, x)


def rcm_least_kernel(n: Int32, by: _I32P, label: _I32P, claim: _I32P, least: _I32P):
    """Per piece the lowest place of a node that is not placed."""
    var r = _gid()
    if r < Int(n) and claim.unsafe_load(Int(by.unsafe_load(r))) == CSG_LVL_UNSET:
        _ = Atomic.min(least.unsafe_offset(Int(label.unsafe_load(r))), Int32(r))


def rcm_seed_kernel(n: Int32, label: _I32P, least: _I32P, seed: _I32P):
    var r = _gid()
    if r < Int(n):
        seed.unsafe_store(r, Int32(1) if least.unsafe_load(Int(label.unsafe_load(r))) == Int32(r) else Int32(0))


def rcm_start_kernel(
    n: Int32, by: _I32P, seed: _I32P, at: _I32P, lo: Int32, order: _I32P, claim: _I32P, piece: _I32P,
):
    """The starts placed, in the degree order; a start's piece is its place there."""
    var r = _gid()
    if r < Int(n) and seed.unsafe_load(r) != Int32(0):
        var v = by.unsafe_load(r)
        order.unsafe_store(Int(lo) + Int(at.unsafe_load(r)), v)
        claim.unsafe_store(Int(v), Int32(0))
        piece.unsafe_store(Int(v), Int32(r))


def rcm_count_kernel(order: _I32P, lo: Int32, fc: Int32, ptr: _I32P, cnt: _I32P):
    var i = _gid()
    if i < Int(fc):
        var u = Int(order.unsafe_load(Int(lo) + i))
        cnt.unsafe_store(i, ptr.unsafe_load(u + 1) - ptr.unsafe_load(u))


def rcm_claim_kernel(order: _I32P, lo: Int32, fc: Int32, ptr: _I32P, nbr: _I32P, off: _I32P, claim: _I32P):
    """Each arc of the level offers its rank (1 ..) to the node it leads to, when that is not placed: a placed node holds
    0 or below (the level's nodes are marked by `rcm_settle_kernel`)."""
    var i = _gid()
    if i < Int(fc):
        var u = Int(order.unsafe_load(Int(lo) + i))
        var r = Int32(1) + off.unsafe_load(i)
        for e in range(Int(ptr.unsafe_load(u)), Int(ptr.unsafe_load(u + 1))):  # u's arcs
            _ = Atomic.min(claim.unsafe_offset(Int(nbr.unsafe_load(e))), r)
            r += 1


def rcm_won_kernel(order: _I32P, lo: Int32, fc: Int32, ptr: _I32P, nbr: _I32P, off: _I32P, claim: _I32P, cnt: _I32P,
                   big: _I32P):
    """How many nodes each node of the level places; whether one places more than RCM_SMALL."""
    var i = _gid()
    if i < Int(fc):
        var u = Int(order.unsafe_load(Int(lo) + i))
        var r = Int32(1) + off.unsafe_load(i)
        var c = Int32(0)
        for e in range(Int(ptr.unsafe_load(u)), Int(ptr.unsafe_load(u + 1))):  # u's arcs
            if claim.unsafe_load(Int(nbr.unsafe_load(e))) == r:
                c += 1
            r += 1
        cnt.unsafe_store(i, c)
        if Int(c) > RCM_SMALL:
            big.unsafe_store(0, Int32(1))


def rcm_place_kernel(
    order: _I32P, lo: Int32, fc: Int32, ptr: _I32P, nbr: _I32P, off: _I32P, claim: _I32P, won: _I32P, degree: _I32P,
    piece: _I32P, above: _I32P,
):
    """Those nodes at the end of the queue, by degree when they are few; each with its piece and the place in the level
    of the node it follows."""
    var i = _gid()
    if i < Int(fc):
        var u = Int(order.unsafe_load(Int(lo) + i))
        var r = Int32(1) + off.unsafe_load(i)
        var begin = Int(lo) + Int(fc) + Int(won.unsafe_load(i))
        var few = Int(won.unsafe_load(i + 1) - won.unsafe_load(i)) <= RCM_SMALL
        var at = begin
        for e in range(Int(ptr.unsafe_load(u)), Int(ptr.unsafe_load(u + 1))):  # u's arcs
            var v = nbr.unsafe_load(e)
            if claim.unsafe_load(Int(v)) == r:
                piece.unsafe_store(Int(v), piece.unsafe_load(u))
                above.unsafe_store(Int(v), Int32(i))
                var k = at
                if few:
                    var d = degree.unsafe_load(Int(v))
                    while k > begin and degree.unsafe_load(Int(order.unsafe_load(k - 1))) > d:
                        order.unsafe_store(k, order.unsafe_load(k - 1))
                        k -= 1
                order.unsafe_store(k, v)
                at += 1
            r += 1


def rcm_level_key_kernel(order: _I32P, begin: Int32, count: Int32, word: _I32P, keys: _U32P, vals: _U32P):
    """The level's nodes under a word of theirs, in the order they stand."""
    var i = _gid()
    if i < Int(count):
        var v = order.unsafe_load(Int(begin) + i)
        keys.unsafe_store(i, UInt32(word.unsafe_load(Int(v))))
        vals.unsafe_store(i, UInt32(v))


def rcm_settle_kernel(order: _I32P, begin: Int32, count: Int32, vals: _U32P, sorted: Int32, claim: _I32P):
    """The level's nodes as they are placed (`sorted`: in the order of `vals`), closed to later claims."""
    var i = _gid()
    if i < Int(count):
        if sorted != 0:
            order.unsafe_store(Int(begin) + i, Int32(vals.unsafe_load(i)))
        claim.unsafe_store(Int(order.unsafe_load(Int(begin) + i)), Int32(0))


def rcm_last_kernel(n: Int32, vals: _U32P, perm: _I32P):
    var i = _gid()
    if i < Int(n):
        perm.unsafe_store(Int(n) - 1 - i, Int32(vals.unsafe_load(i)))


# ---------------------------------------------------------------- the device driver


def _rcm_device(g: CsgGraph, symmetric: Bool, mut stay: GraphLent) raises -> List[Int32]:
    var n = g.n
    var ctx = _dev_ctx()
    var dg = _DevGraph(ctx, g, not symmetric)
    var arcs = _DevArcs(ctx, dg, symmetric, False, True)
    var m = arcs.count
    var sorter = DevSorter(ctx, max(n, 1 if symmetric else m))
    var ptr = ctx.enqueue_create_buffer[DType.int32](n + 1)
    var nbr = ctx.enqueue_create_buffer[DType.int32](max(m, 1))
    if symmetric or m == 0:
        swap(ptr, arcs.rp)
        swap(nbr, arcs.adj)
    else:
        # the arcs hold both directions, so turning them over sorts every node's neighbours; a repeat is dropped
        var tails = ctx.enqueue_create_buffer[DType.uint32](m)
        var heads = ctx.enqueue_create_buffer[DType.uint32](m)
        var new = ctx.enqueue_create_buffer[DType.int32](m)
        ctx.enqueue_function[rcm_turn_kernel](Int32(n), arcs.rp.unsafe_ptr(), arcs.adj.unsafe_ptr(), heads.unsafe_ptr(),
                                              tails.unsafe_ptr(), grid_dim=_blocks(n), block_dim=CSG_TPB)
        sorter.sort(ctx, m, heads, tails)
        ctx.enqueue_function[rcm_new_kernel](Int32(m), arcs.rp.unsafe_ptr(), heads.unsafe_ptr(), tails.unsafe_ptr(),
                                             new.unsafe_ptr(), grid_dim=_blocks(m), block_dim=CSG_TPB)
        var at = _dev_scan(ctx, new, m)
        ctx.enqueue_function[rcm_pack_kernel](Int32(m), tails.unsafe_ptr(), new.unsafe_ptr(), at.unsafe_ptr(),
                                              nbr.unsafe_ptr(), grid_dim=_blocks(m), block_dim=CSG_TPB)
        ctx.enqueue_function[rcm_starts_kernel](Int32(n), arcs.rp.unsafe_ptr(), at.unsafe_ptr(), ptr.unsafe_ptr(),
                                                grid_dim=_blocks(n + 1), block_dim=CSG_TPB)
        ctx.synchronize()
        _ = tails^
        _ = heads^
        _ = new^
        _ = at^
    # the degree order, and the pieces' labels in it
    var degree = ctx.enqueue_create_buffer[DType.int32](n)
    var keys = ctx.enqueue_create_buffer[DType.uint32](n)
    var vals = ctx.enqueue_create_buffer[DType.uint32](n)
    var by = ctx.enqueue_create_buffer[DType.int32](n)
    var rank = ctx.enqueue_create_buffer[DType.int32](n)
    var label = ctx.enqueue_create_buffer[DType.int32](n)
    var word = ctx.enqueue_create_buffer[DType.int32](1)
    ctx.enqueue_function[rcm_degree_kernel](Int32(n), ptr.unsafe_ptr(), dg.indptr.unsafe_ptr(), dg.indices.unsafe_ptr(),
                                            degree.unsafe_ptr(), keys.unsafe_ptr(), vals.unsafe_ptr(),
                                            grid_dim=_blocks(n), block_dim=CSG_TPB)
    sorter.sort(ctx, n, keys, vals)
    ctx.enqueue_function[rcm_rank_kernel](Int32(n), vals.unsafe_ptr(), by.unsafe_ptr(), rank.unsafe_ptr(),
                                          label.unsafe_ptr(), grid_dim=_blocks(n), block_dim=CSG_TPB)
    var moved = True
    var rounds = 1
    while moved:  # driver-loop: to the fixed point (one word read per batch of rounds)
        for r in range(rounds):  # driver-loop: over the batch's rounds
            if r == rounds - 1:
                ctx.enqueue_memset(word, Int32(0))
            ctx.enqueue_function[rcm_join_kernel](Int32(n), ptr.unsafe_ptr(), nbr.unsafe_ptr(), rank.unsafe_ptr(),
                                                  label.unsafe_ptr(), word.unsafe_ptr(), grid_dim=_blocks(n),
                                                  block_dim=CSG_TPB)
            ctx.enqueue_function[rcm_follow_kernel](Int32(n), label.unsafe_ptr(), grid_dim=_blocks(n),
                                                    block_dim=CSG_TPB)
        moved = _dev_word(ctx, word, 0) != 0
        rounds = _next_rounds(rounds, n + m)
    # the queues
    var order = ctx.enqueue_create_buffer[DType.int32](n)
    var claim = ctx.enqueue_create_buffer[DType.int32](n)
    var piece = ctx.enqueue_create_buffer[DType.int32](n)
    var above = ctx.enqueue_create_buffer[DType.int32](n)
    var least = ctx.enqueue_create_buffer[DType.int32](n)
    var cnt = ctx.enqueue_create_buffer[DType.int32](n)
    ctx.enqueue_memset(claim, CSG_LVL_UNSET)
    var levels = _DevLevels(ctx, n)
    var got = List[Int32](length=2, fill=Int32(0))  # the nodes a level meets, whether one meets more than RCM_SMALL
    var lo = 0
    while lo < n:  # driver-loop: over the rounds of starts (one, but for a matrix that symmetric_mode misnames)
        ctx.enqueue_memset(least, CSG_LVL_UNSET)
        ctx.enqueue_function[rcm_least_kernel](Int32(n), by.unsafe_ptr(), label.unsafe_ptr(), claim.unsafe_ptr(),
                                               least.unsafe_ptr(), grid_dim=_blocks(n), block_dim=CSG_TPB)
        ctx.enqueue_function[rcm_seed_kernel](Int32(n), label.unsafe_ptr(), least.unsafe_ptr(), cnt.unsafe_ptr(),
                                              grid_dim=_blocks(n), block_dim=CSG_TPB)
        var starts = _dev_scan(ctx, cnt, n)
        var fc = _dev_word(ctx, starts, n)
        ctx.enqueue_function[rcm_start_kernel](
            Int32(n), by.unsafe_ptr(), cnt.unsafe_ptr(), starts.unsafe_ptr(), Int32(lo), order.unsafe_ptr(),
            claim.unsafe_ptr(), piece.unsafe_ptr(), grid_dim=_blocks(n), block_dim=CSG_TPB)
        ctx.synchronize()
        _ = starts^
        while fc > 0:  # driver-loop: over the levels (two words read per level, one wait)
            ctx.enqueue_function[rcm_count_kernel](order.unsafe_ptr(), Int32(lo), Int32(fc), ptr.unsafe_ptr(),
                                                   cnt.unsafe_ptr(), grid_dim=_blocks(fc), block_dim=CSG_TPB)
            levels.rank_arcs(ctx, cnt, fc)
            ctx.enqueue_memset(word, Int32(0))
            ctx.enqueue_function[rcm_claim_kernel](
                order.unsafe_ptr(), Int32(lo), Int32(fc), ptr.unsafe_ptr(), nbr.unsafe_ptr(), levels.off.unsafe_ptr(),
                claim.unsafe_ptr(), grid_dim=_blocks(fc), block_dim=CSG_TPB)
            ctx.enqueue_function[rcm_won_kernel](
                order.unsafe_ptr(), Int32(lo), Int32(fc), ptr.unsafe_ptr(), nbr.unsafe_ptr(), levels.off.unsafe_ptr(),
                claim.unsafe_ptr(), cnt.unsafe_ptr(), word.unsafe_ptr(), grid_dim=_blocks(fc), block_dim=CSG_TPB)
            levels.rank_met(ctx, cnt, fc)
            ctx.enqueue_function[rcm_place_kernel](  # (the last level meets nothing and places nothing)
                order.unsafe_ptr(), Int32(lo), Int32(fc), ptr.unsafe_ptr(), nbr.unsafe_ptr(), levels.off.unsafe_ptr(),
                claim.unsafe_ptr(), levels.won.unsafe_ptr(), degree.unsafe_ptr(), piece.unsafe_ptr(), above.unsafe_ptr(),
                grid_dim=_blocks(fc), block_dim=CSG_TPB)
            _queue_word(ctx, levels.won, fc, got, 0)
            _queue_word(ctx, word, 0, got, 1)
            step_count_sync()
            ctx.synchronize()
            var met = Int(got[0])
            if met > 0:
                var many = got[1] != 0
                if many:  # by degree, then by the node they follow, both stable
                    ctx.enqueue_function[rcm_level_key_kernel](
                        order.unsafe_ptr(), Int32(lo + fc), Int32(met), degree.unsafe_ptr(), keys.unsafe_ptr(),
                        vals.unsafe_ptr(), grid_dim=_blocks(met), block_dim=CSG_TPB)
                    sorter.sort(ctx, met, keys, vals)
                    ctx.enqueue_function[rcm_settle_kernel](
                        order.unsafe_ptr(), Int32(lo + fc), Int32(met), vals.unsafe_ptr(), Int32(1), claim.unsafe_ptr(),
                        grid_dim=_blocks(met), block_dim=CSG_TPB)
                    ctx.enqueue_function[rcm_level_key_kernel](
                        order.unsafe_ptr(), Int32(lo + fc), Int32(met), above.unsafe_ptr(), keys.unsafe_ptr(),
                        vals.unsafe_ptr(), grid_dim=_blocks(met), block_dim=CSG_TPB)
                    sorter.sort(ctx, met, keys, vals)
                ctx.enqueue_function[rcm_settle_kernel](
                    order.unsafe_ptr(), Int32(lo + fc), Int32(met), vals.unsafe_ptr(), Int32(1 if many else 0),
                    claim.unsafe_ptr(), grid_dim=_blocks(met), block_dim=CSG_TPB)
            lo += fc
            fc = met
    _ = len(got)
    # the queues behind each other, reversed
    ctx.enqueue_function[rcm_level_key_kernel](order.unsafe_ptr(), Int32(0), Int32(n), piece.unsafe_ptr(),
                                               keys.unsafe_ptr(), vals.unsafe_ptr(), grid_dim=_blocks(n),
                                               block_dim=CSG_TPB)
    sorter.sort(ctx, n, keys, vals)
    ctx.enqueue_function[rcm_last_kernel](Int32(n), vals.unsafe_ptr(), order.unsafe_ptr(), grid_dim=_blocks(n),
                                          block_dim=CSG_TPB)
    var perm = List[Int32]()
    if g.lent():
        stay.keep_ids(ctx, order, n)
    else:
        perm = transfer_download_list[DType.int32](ctx, order, n)
    ctx.synchronize()
    _ = levels^
    _ = dg^
    _ = arcs^
    _ = sorter^
    _ = ptr^
    _ = nbr^
    _ = degree^
    _ = keys^
    _ = vals^
    _ = by^
    _ = rank^
    _ = label^
    _ = word^
    _ = order^
    _ = claim^
    _ = piece^
    _ = above^
    _ = least^
    _ = cnt^
    return perm^
