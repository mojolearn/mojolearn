# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE OTHER GRAPH ROUTINES OF `sparse.csgraph` (lane w780, 2026-12-23), on the graph, the arcs and the transpose of
x_neighbors/csgraph_run.mojo (its module note: what an edge is, THE ARCS, THE TRANSPOSE):

  floyd_warshall            both columns: one item per (i, j) cell per node k, in the order of k
  strong components         the CPU column Tarjan's walk; a GPU column rounds of trimming, spreading the lowest node
                            forward and marking backward. The partition is the graph's own, and both number it by lowest
                            node, so the labels are the same words
  breadth_first_order       the CPU column a queue; a GPU column a level at a time, a node taking the place its first
                            arc in queue order gives it (the least arc rank, an integer minimum), so the order is the
                            queue's own
  depth_first_order, reverse_cuthill_mckee, maximum_flow     the CPU, whatever the library: SERIAL BY NATURE. A
                            depth-first walk's next node depends on every node the walk has met; Cuthill and McKee's
                            next place on every place before it; an augmenting path on the residual capacities the
                            path before it left. A GPU library's entry says so in the call's notice
                            (core/host_ran.mojo).

The predecessors and the order are integers; Floyd and Warshall's sums are float32, each `a + b` rounded once, in the
order of k, so every column gives the same words. No state."""
from std.atomic import Atomic
from max.gpu.host import DeviceBuffer, DeviceContext
from checks.numerics import ftz, identical_mul
from core.host_column import host_items
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.transfer import transfer_download_list
from x_decomp.graph_cells import SP_NO_PRED
from x_neighbors.csgraph_run import (
    CsgGraph, CsgPaths, CSG_TPB, CSG_CYCLE_SLACK, CSG_LVL_UNSET, csg_weight, csg_keep, csg_transpose_host, _DevGraph,
    _DevArcs, _dev_ctx, _dev_scan, _dev_word, _host_arcs, _host_check_columns, _blocks, _gid, _ip, _fp, _offsets, _I32P,
    _F32P, _cycle_refused,
)

comptime CSG_FAR = Float32.MAX * Float32(2)


# ---------------------------------------------------------------- floyd_warshall


@always_inline
def fw_start_row(u: Int, n: Int, rp: _I32P, adj: _I32P, wt: _F32P, loop: Float32, dist: _F32P, pred: _I32P):
    """Row u before the first node: 0 at u (`loop` when a negative self loop is stored), the least weight of its arcs to
    each node, else unreached; the predecessor u where there is an arc."""
    for v in range(n):  # row u
        dist.unsafe_store(u * n + v, CSG_FAR)
        pred.unsafe_store(u * n + v, SP_NO_PRED)
    dist.unsafe_store(u * n + u, loop)
    for e in range(Int(rp.unsafe_load(u)), Int(rp.unsafe_load(u + 1))):  # u's arcs
        var at = u * n + Int(adj.unsafe_load(e))
        if wt.unsafe_load(e) < dist.unsafe_load(at):
            dist.unsafe_store(at, wt.unsafe_load(e))
            pred.unsafe_store(at, Int32(u))


@always_inline
def fw_loop(u: Int, indptr: _I32P, indices: _I32P, data: _F32P, has_data: Bool, unweighted: Bool) -> Float32:
    """The least of 0 and u's stored self loops (a negative one is a negative cycle)."""
    var least = Float32(0)
    if has_data and not unweighted:
        for e in range(Int(indptr.unsafe_load(u)), Int(indptr.unsafe_load(u + 1))):  # row u
            if Int(indices.unsafe_load(e)) == u:
                var w = csg_weight(data, has_data, e)
                if csg_keep(w, False) and w < least:
                    least = w
    return least


@always_inline
def fw_cell(i: Int, j: Int, k: Int, n: Int, dist: _F32P, pred: _I32P):
    """Cell (i, j) through node k. Row k and column k do not change in their own step, so the cells of a step are
    independent. On the diagonal a sum that is only a rounding below 0 is no cycle (CSG_CYCLE_SLACK)."""
    if i == k or j == k:
        return
    var a = dist.unsafe_load(i * n + k)
    var b = dist.unsafe_load(k * n + j)
    if a == CSG_FAR or b == CSG_FAR:
        return
    var nd = ftz(a + b)
    if not (nd < dist.unsafe_load(i * n + j)):
        return
    if i == j and not (nd < -ftz(identical_mul(CSG_CYCLE_SLACK, abs(a) + abs(b)))):
        return
    dist.unsafe_store(i * n + j, nd)
    pred.unsafe_store(i * n + j, pred.unsafe_load(k * n + j))


def fw_start_kernel(
    n: Int32, rp: _I32P, adj: _I32P, wt: _F32P, indptr: _I32P, indices: _I32P, data: _F32P, has_data: Int32,
    unweighted: Int32, dist: _F32P, pred: _I32P,
):
    var u = _gid()
    if u < Int(n):
        fw_start_row(u, Int(n), rp, adj, wt, fw_loop(u, indptr, indices, data, has_data != 0, unweighted != 0), dist,
                     pred)


def fw_step_kernel(n: Int32, cells: Int64, k: Int32, dist: _F32P, pred: _I32P):
    var t = _gid()
    if t < Int(cells):
        var i = t // Int(n)
        fw_cell(i, t - i * Int(n), Int(k), Int(n), dist, pred)


def fw_cycle_kernel(n: Int32, dist: _F32P, node: _I32P):
    var u = _gid()
    if u < Int(n) and dist.unsafe_load(u * Int(n) + u) < Float32(0):
        _ = Atomic.min(node, Int32(u))


def csg_floyd_warshall(g: CsgGraph, directed: Bool, unweighted: Bool, want_pred: Bool) raises -> CsgPaths:
    """`scipy.sparse.csgraph.floyd_warshall`: every pair's shortest distance (n x n) and, with `want_pred`, the
    predecessors. Negative weights are taken; a negative cycle is refused."""
    var n = g.n
    var res = CsgPaths()
    res.rows = n
    if n == 0:
        return res^
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        _host_check_columns(g)
        var tptr = List[Int32](length=n + 1, fill=Int32(0))
        var tent = List[Int32](length=1, fill=Int32(0))
        var erow = List[Int32](length=1, fill=Int32(0))
        if not directed:
            csg_transpose_host(g, tptr, tent, erow)
        var rp = List[Int32]()
        var adj = List[Int32]()
        var wt = List[Float32]()
        _ = _host_arcs(g, directed, False, unweighted, tptr, tent, erow, rp, adj, wt)
        res.dist = List[Float32](length=n * n, fill=Float32(0))
        res.pred = List[Int32](length=n * n, fill=SP_NO_PRED)
        var prp = _ip(rp)
        var pa = _ip(adj)
        var pw = _fp(wt)
        var pd = _fp(res.dist)
        var pp = _ip(res.pred)
        var ip = _I32P(unsafe_from_address=g.indptr)
        var ix = _I32P(unsafe_from_address=g.indices)
        var dp = _F32P(unsafe_from_address=g.data)
        var has_data = g.data != 0

        def start(u: Int) {imm n, imm prp, imm pa, imm pw, imm ip, imm ix, imm dp, imm has_data, imm unweighted, imm pd,
                           imm pp}:
            fw_start_row(u, n, prp, pa, pw, fw_loop(u, ip, ix, dp, has_data, unweighted), pd, pp)

        host_items(start, n, n * n)
        for k in range(n):  # driver-loop: over the nodes a path may pass (each step reads the one before)
            def through(i: Int) {imm n, imm k, imm pd, imm pp}:
                if i != k and pd.unsafe_load(i * n + k) != CSG_FAR:
                    for j in range(n):  # row i
                        fw_cell(i, j, k, n, pd, pp)

            host_items(through, n, n * n)
        for u in range(n):  # the diagonal (one compare a node)
            if res.dist[u * n + u] < Float32(0):
                _cycle_refused(u)
        _ = rp^
        _ = adj^
        _ = wt^
    else:
        var ctx = _dev_ctx()
        var dg = _DevGraph(ctx, g, not directed)
        var arcs = _DevArcs(ctx, dg, directed, False, unweighted)
        var dist = ctx.enqueue_create_buffer[DType.float32](n * n)
        var pred = ctx.enqueue_create_buffer[DType.int32](n * n)
        var node = ctx.enqueue_create_buffer[DType.int32](1)
        ctx.enqueue_memset(node, CSG_LVL_UNSET)
        ctx.enqueue_function[fw_start_kernel](
            Int32(n), arcs.rp.unsafe_ptr(), arcs.adj.unsafe_ptr(), arcs.wt.unsafe_ptr(), dg.indptr.unsafe_ptr(),
            dg.indices.unsafe_ptr(), dg.data.unsafe_ptr(), dg.has_data, Int32(1 if unweighted else 0), dist.unsafe_ptr(),
            pred.unsafe_ptr(), grid_dim=_blocks(n), block_dim=CSG_TPB)
        for k in range(n):  # driver-loop: over the nodes a path may pass (each step reads the one before)
            ctx.enqueue_function[fw_step_kernel](Int32(n), Int64(n * n), Int32(k), dist.unsafe_ptr(), pred.unsafe_ptr(),
                                                 grid_dim=_blocks(n * n), block_dim=CSG_TPB)
        ctx.enqueue_function[fw_cycle_kernel](Int32(n), dist.unsafe_ptr(), node.unsafe_ptr(), grid_dim=_blocks(n),
                                              block_dim=CSG_TPB)
        var bad = _dev_word(ctx, node, 0)
        if bad != Int(CSG_LVL_UNSET):
            _cycle_refused(bad)
        res.dist = transfer_download_list[DType.float32](ctx, dist, n * n)
        if want_pred:
            res.pred = transfer_download_list[DType.int32](ctx, pred, n * n)
        ctx.synchronize()
        _ = dg^
        _ = arcs^
        _ = dist^
        _ = pred^
        _ = node^
    return res^


# ---------------------------------------------------------------- strong components
#
# The device rounds. `comp[v]` is -1 while v is undecided. A round (1) decides every node without an undecided in-arc or
# without an undecided out-arc: it is a component of its own; again until none is left; (2) gives every undecided node
# the lowest node that reaches it (`color`, from itself down along the in-arcs to a fixed point); a node that keeps its own
# number is the lowest of its component, since a lower one of the component would have reached it; (3) marks, from those
# nodes backward along the arcs, the nodes of the same color that reach them: a color's marked nodes are its component.
# Each fixed point is unique, so threads that read a word another has just lowered change the count of launches, not
# the answer.


@always_inline
def scc_trim_node(
    v: Int, rp: _I32P, adj: _I32P, tptr: _I32P, tent: _I32P, erow: _I32P, data: _F32P, has_data: Bool, comp: _I32P,
) -> Bool:
    """v is alone: no arc to, or no arc from, another undecided node."""
    if comp.unsafe_load(v) >= Int32(0):
        return False
    var leaves = False
    for e in range(Int(rp.unsafe_load(v)), Int(rp.unsafe_load(v + 1))):  # v's arcs
        if comp.unsafe_load(Int(adj.unsafe_load(e))) < Int32(0):
            leaves = True
            break
    var enters = False
    if leaves:
        for k in range(Int(tptr.unsafe_load(v)), Int(tptr.unsafe_load(v + 1))):  # column v
            var e = Int(tent.unsafe_load(k))
            var u = Int(erow.unsafe_load(e))
            if u != v and comp.unsafe_load(u) < Int32(0) and csg_keep(csg_weight(data, has_data, e), False):
                enters = True
                break
    if leaves and enters:
        return False
    comp.unsafe_store(v, Int32(v))
    return True


@always_inline
def scc_color_node(
    v: Int, tptr: _I32P, tent: _I32P, erow: _I32P, data: _F32P, has_data: Bool, comp: _I32P, color: _I32P,
) -> Bool:
    """v takes the lowest color of its undecided in-neighbours; whether it changed."""
    if comp.unsafe_load(v) >= Int32(0):
        return False
    var old = color.unsafe_load(v)
    var least = old
    for k in range(Int(tptr.unsafe_load(v)), Int(tptr.unsafe_load(v + 1))):  # column v
        var e = Int(tent.unsafe_load(k))
        var u = Int(erow.unsafe_load(e))
        if comp.unsafe_load(u) < Int32(0) and csg_keep(csg_weight(data, has_data, e), False):
            var c = color.unsafe_load(u)
            if c < least:
                least = c
    if least == old:
        return False
    color.unsafe_store(v, least)
    return True


@always_inline
def scc_mark_node(v: Int, rp: _I32P, adj: _I32P, comp: _I32P, color: _I32P, mark: _I32P) -> Bool:
    """v is marked when an arc of it leads to a marked node of its color; whether it is newly marked."""
    if comp.unsafe_load(v) >= Int32(0) or mark.unsafe_load(v) != Int32(0):
        return False
    var c = color.unsafe_load(v)
    for e in range(Int(rp.unsafe_load(v)), Int(rp.unsafe_load(v + 1))):  # v's arcs
        var w = Int(adj.unsafe_load(e))
        if mark.unsafe_load(w) != Int32(0) and color.unsafe_load(w) == c:
            mark.unsafe_store(v, Int32(1))
            return True
    return False


def scc_trim_kernel(
    n: Int32, rp: _I32P, adj: _I32P, tptr: _I32P, tent: _I32P, erow: _I32P, data: _F32P, has_data: Int32, comp: _I32P,
    moved: _I32P,
):
    var v = _gid()
    if v < Int(n) and scc_trim_node(v, rp, adj, tptr, tent, erow, data, has_data != 0, comp):
        moved.unsafe_store(0, Int32(1))


def scc_begin_kernel(n: Int32, comp: _I32P, color: _I32P, mark: _I32P, left: _I32P):
    """Every undecided node its own color, none marked; whether one is left."""
    var v = _gid()
    if v < Int(n):
        mark.unsafe_store(v, Int32(0))
        color.unsafe_store(v, Int32(v))
        if comp.unsafe_load(v) < Int32(0):
            left.unsafe_store(0, Int32(1))


def scc_color_kernel(
    n: Int32, tptr: _I32P, tent: _I32P, erow: _I32P, data: _F32P, has_data: Int32, comp: _I32P, color: _I32P,
    moved: _I32P,
):
    var v = _gid()
    if v < Int(n) and scc_color_node(v, tptr, tent, erow, data, has_data != 0, comp, color):
        moved.unsafe_store(0, Int32(1))


def scc_root_kernel(n: Int32, comp: _I32P, color: _I32P, mark: _I32P):
    var v = _gid()
    if v < Int(n) and comp.unsafe_load(v) < Int32(0) and color.unsafe_load(v) == Int32(v):
        mark.unsafe_store(v, Int32(1))


def scc_mark_kernel(n: Int32, rp: _I32P, adj: _I32P, comp: _I32P, color: _I32P, mark: _I32P, moved: _I32P):
    var v = _gid()
    if v < Int(n) and scc_mark_node(v, rp, adj, comp, color, mark):
        moved.unsafe_store(0, Int32(1))


def scc_decide_kernel(n: Int32, comp: _I32P, color: _I32P, mark: _I32P):
    var v = _gid()
    if v < Int(n) and mark.unsafe_load(v) != Int32(0):
        comp.unsafe_store(v, color.unsafe_load(v))


def scc_first_kernel(n: Int32, comp: _I32P, first: _I32P):
    var v = _gid()
    if v < Int(n):
        first.unsafe_store(v, Int32(1) if comp.unsafe_load(v) == Int32(v) else Int32(0))


def scc_label_kernel(n: Int32, comp: _I32P, rank: _I32P, labels: _I32P):
    var v = _gid()
    if v < Int(n):
        labels.unsafe_store(v, rank.unsafe_load(Int(comp.unsafe_load(v))))


def _scc_host(n: Int, rp: List[Int32], adj: List[Int32]) -> List[Int32]:
    """Tarjan's walk without recursion: per node the root of its component. Serial by nature (one stack), linear in the
    nodes and arcs."""
    var index = List[Int32](length=n, fill=Int32(-1))
    var low = List[Int32](length=n, fill=Int32(0))
    var held = List[Bool](length=n, fill=False)
    var at = List[Int32](capacity=n)  # each node's next arc
    for v in range(n):  # the nodes' first arcs
        at.append(rp[v])
    var root = List[Int32](length=n, fill=Int32(0))
    var stack = List[Int32]()
    var path = List[Int32]()
    var count = Int32(0)
    for s in range(n):  # the walks (serial by nature: each skips what the ones before it met)
        if index[s] >= 0:
            continue
        path.append(Int32(s))
        while len(path) > 0:
            var v = Int(path[len(path) - 1])
            if index[v] < 0:
                index[v] = count
                low[v] = count
                count += 1
                stack.append(Int32(v))
                held[v] = True
            if at[v] < rp[v + 1]:
                var w = Int(adj[Int(at[v])])
                at[v] += 1
                if index[w] < 0:
                    path.append(Int32(w))
                elif held[w] and index[w] < low[v]:
                    low[v] = index[w]
                continue
            _ = path.pop()
            if len(path) > 0:
                var p = Int(path[len(path) - 1])
                if low[v] < low[p]:
                    low[p] = low[v]
            if low[v] == index[v]:
                while True:
                    var w = Int(stack.pop())
                    held[w] = False
                    root[w] = Int32(v)
                    if w == v:
                        break
    return root^


def csg_strong_components(g: CsgGraph, mut labels: List[Int32]) raises -> Int:
    """The strongly connected components of a directed graph, numbered in the order of their lowest node, as the weak
    ones are; returns their count."""
    var n = g.n
    labels = List[Int32]()
    if n == 0:
        return 0
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        _host_check_columns(g)
        var tptr = List[Int32](length=n + 1, fill=Int32(0))
        var tent = List[Int32](length=1, fill=Int32(0))
        var erow = List[Int32](length=1, fill=Int32(0))
        var rp = List[Int32]()
        var adj = List[Int32]()
        var wt = List[Float32]()
        _ = _host_arcs(g, True, False, True, tptr, tent, erow, rp, adj, wt)
        var root = _scc_host(n, rp, adj)
        var number = List[Int32](length=n, fill=Int32(-1))
        var count = Int32(0)
        for v in range(n):  # the components in the order of their lowest node
            var r = Int(root[v])
            if number[r] < 0:
                number[r] = count
                count += 1
            labels.append(number[r])
        return Int(count)
    else:
        var ctx = _dev_ctx()
        var dg = _DevGraph(ctx, g, True)
        var arcs = _DevArcs(ctx, dg, True, False, True)
        var comp = ctx.enqueue_create_buffer[DType.int32](n)
        var color = ctx.enqueue_create_buffer[DType.int32](n)
        var mark = ctx.enqueue_create_buffer[DType.int32](n)
        var word = ctx.enqueue_create_buffer[DType.int32](1)
        ctx.enqueue_memset(comp, Int32(-1))
        while True:  # driver-loop: over the rounds (each on the nodes the last one left)
            var moved = True
            while moved:  # driver-loop: to the fixed point (one word read per launch)
                ctx.enqueue_memset(word, Int32(0))
                ctx.enqueue_function[scc_trim_kernel](
                    Int32(n), arcs.rp.unsafe_ptr(), arcs.adj.unsafe_ptr(), dg.tptr.unsafe_ptr(), dg.tent.unsafe_ptr(),
                    dg.erow.unsafe_ptr(), dg.data.unsafe_ptr(), dg.has_data, comp.unsafe_ptr(), word.unsafe_ptr(),
                    grid_dim=_blocks(n), block_dim=CSG_TPB)
                moved = _dev_word(ctx, word, 0) != 0
            ctx.enqueue_memset(word, Int32(0))
            ctx.enqueue_function[scc_begin_kernel](Int32(n), comp.unsafe_ptr(), color.unsafe_ptr(), mark.unsafe_ptr(),
                                                   word.unsafe_ptr(), grid_dim=_blocks(n), block_dim=CSG_TPB)
            if _dev_word(ctx, word, 0) == 0:
                break
            moved = True
            while moved:  # driver-loop: to the fixed point
                ctx.enqueue_memset(word, Int32(0))
                ctx.enqueue_function[scc_color_kernel](
                    Int32(n), dg.tptr.unsafe_ptr(), dg.tent.unsafe_ptr(), dg.erow.unsafe_ptr(), dg.data.unsafe_ptr(),
                    dg.has_data, comp.unsafe_ptr(), color.unsafe_ptr(), word.unsafe_ptr(), grid_dim=_blocks(n),
                    block_dim=CSG_TPB)
                moved = _dev_word(ctx, word, 0) != 0
            ctx.enqueue_function[scc_root_kernel](Int32(n), comp.unsafe_ptr(), color.unsafe_ptr(), mark.unsafe_ptr(),
                                                  grid_dim=_blocks(n), block_dim=CSG_TPB)
            moved = True
            while moved:  # driver-loop: to the fixed point
                ctx.enqueue_memset(word, Int32(0))
                ctx.enqueue_function[scc_mark_kernel](
                    Int32(n), arcs.rp.unsafe_ptr(), arcs.adj.unsafe_ptr(), comp.unsafe_ptr(), color.unsafe_ptr(),
                    mark.unsafe_ptr(), word.unsafe_ptr(), grid_dim=_blocks(n), block_dim=CSG_TPB)
                moved = _dev_word(ctx, word, 0) != 0
            ctx.enqueue_function[scc_decide_kernel](Int32(n), comp.unsafe_ptr(), color.unsafe_ptr(), mark.unsafe_ptr(),
                                                    grid_dim=_blocks(n), block_dim=CSG_TPB)
        ctx.enqueue_function[scc_first_kernel](Int32(n), comp.unsafe_ptr(), mark.unsafe_ptr(), grid_dim=_blocks(n),
                                               block_dim=CSG_TPB)
        var rank = _dev_scan(ctx, mark, n)
        ctx.enqueue_function[scc_label_kernel](Int32(n), comp.unsafe_ptr(), rank.unsafe_ptr(), color.unsafe_ptr(),
                                               grid_dim=_blocks(n), block_dim=CSG_TPB)
        var count = _dev_word(ctx, rank, n)
        labels = transfer_download_list[DType.int32](ctx, color, n)
        ctx.synchronize()
        _ = dg^
        _ = arcs^
        _ = comp^
        _ = color^
        _ = mark^
        _ = word^
        _ = rank^
        return count


# ---------------------------------------------------------------- breadth_first_order, depth_first_order


struct CsgOrder(Movable):
    """A traversal: the nodes met, in order, and every node's predecessor (-9999: the start, or not met)."""
    var order: List[Int32]
    var pred: List[Int32]

    def __init__(out self):
        self.order = List[Int32]()
        self.pred = List[Int32]()


def bfs_count_kernel(front: _I32P, lo: Int32, fc: Int32, rp: _I32P, cnt: _I32P):
    """The arcs of each node of the level."""
    var i = _gid()
    if i < Int(fc):
        var u = Int(front.unsafe_load(Int(lo) + i))
        cnt.unsafe_store(i, rp.unsafe_load(u + 1) - rp.unsafe_load(u))


def bfs_claim_kernel(front: _I32P, lo: Int32, fc: Int32, rp: _I32P, adj: _I32P, off: _I32P, base: Int32, claim: _I32P):
    """Each arc of the level offers its rank (every arc ranked in queue order, over all levels) to the node it leads to;
    a node met before holds a lower rank and keeps it."""
    var i = _gid()
    if i < Int(fc):
        var u = Int(front.unsafe_load(Int(lo) + i))
        var r = base + off.unsafe_load(i)
        for e in range(Int(rp.unsafe_load(u)), Int(rp.unsafe_load(u + 1))):  # u's arcs
            _ = Atomic.min(claim.unsafe_offset(Int(adj.unsafe_load(e))), r)
            r += 1


def bfs_won_kernel(
    front: _I32P, lo: Int32, fc: Int32, rp: _I32P, adj: _I32P, off: _I32P, base: Int32, claim: _I32P, cnt: _I32P,
):
    """How many nodes each node of the level meets first."""
    var i = _gid()
    if i < Int(fc):
        var u = Int(front.unsafe_load(Int(lo) + i))
        var r = base + off.unsafe_load(i)
        var c = Int32(0)
        for e in range(Int(rp.unsafe_load(u)), Int(rp.unsafe_load(u + 1))):  # u's arcs
            if claim.unsafe_load(Int(adj.unsafe_load(e))) == r:
                c += 1
            r += 1
        cnt.unsafe_store(i, c)


def bfs_place_kernel(
    front: _I32P, lo: Int32, fc: Int32, rp: _I32P, adj: _I32P, off: _I32P, base: Int32, claim: _I32P, won: _I32P,
    pred: _I32P,
):
    """Those nodes in arc order at the end of the queue, u their predecessor."""
    var i = _gid()
    if i < Int(fc):
        var u = Int(front.unsafe_load(Int(lo) + i))
        var r = base + off.unsafe_load(i)
        var at = Int(lo) + Int(fc) + Int(won.unsafe_load(i))
        for e in range(Int(rp.unsafe_load(u)), Int(rp.unsafe_load(u + 1))):  # u's arcs
            var v = Int(adj.unsafe_load(e))
            if claim.unsafe_load(v) == r:
                front.unsafe_store(at, Int32(v))
                pred.unsafe_store(v, Int32(u))
                at += 1
            r += 1


def _arcs_on_host(g: CsgGraph, directed: Bool, mut rp: List[Int32], mut adj: List[Int32]) raises:
    """The arcs as host words, whatever the column (the walks that are serial by nature)."""
    _host_check_columns(g)
    var tptr = List[Int32](length=g.n + 1, fill=Int32(0))
    var tent = List[Int32](length=1, fill=Int32(0))
    var erow = List[Int32](length=1, fill=Int32(0))
    if not directed:
        csg_transpose_host(g, tptr, tent, erow)
    var wt = List[Float32]()
    _ = _host_arcs(g, directed, False, True, tptr, tent, erow, rp, adj, wt)


def csg_breadth_first(g: CsgGraph, start: Int, directed: Bool) raises -> CsgOrder:
    """`scipy.sparse.csgraph.breadth_first_order`: from `start`, each node's unmet neighbours in the order its row (then,
    undirected, its column) stores them."""
    var n = g.n
    var res = CsgOrder()
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var rp = List[Int32]()
        var adj = List[Int32]()
        _arcs_on_host(g, directed, rp, adj)
        var met = List[Bool](length=n, fill=False)
        res.pred = List[Int32](length=n, fill=SP_NO_PRED)
        res.order.append(Int32(start))
        met[start] = True
        var at = 0
        while at < len(res.order):  # the queue (serial by nature on one thread: a place depends on every place before it)
            var u = Int(res.order[at])
            at += 1
            for e in range(Int(rp[u]), Int(rp[u + 1])):  # u's arcs
                var v = Int(adj[e])
                if not met[v]:
                    met[v] = True
                    res.order.append(Int32(v))
                    res.pred[v] = Int32(u)
        return res^
    else:
        var ctx = _dev_ctx()
        var dg = _DevGraph(ctx, g, not directed)
        var arcs = _DevArcs(ctx, dg, directed, False, True)
        var order = ctx.enqueue_create_buffer[DType.int32](n)
        var pred = ctx.enqueue_create_buffer[DType.int32](n)
        var claim = ctx.enqueue_create_buffer[DType.int32](n)
        var cnt = ctx.enqueue_create_buffer[DType.int32](n)
        ctx.enqueue_memset(pred, SP_NO_PRED)
        ctx.enqueue_memset(claim, CSG_LVL_UNSET)
        var first = order.create_sub_buffer[DType.int32](0, 1)
        ctx.enqueue_memset(first, Int32(start))
        var own = claim.create_sub_buffer[DType.int32](start, 1)
        ctx.enqueue_memset(own, Int32(0))  # the start's rank: before every arc's
        var lo = 0
        var fc = 1
        var base = 1
        while fc > 0:  # driver-loop: over the levels (two words read per level)
            ctx.enqueue_function[bfs_count_kernel](order.unsafe_ptr(), Int32(lo), Int32(fc), arcs.rp.unsafe_ptr(),
                                                   cnt.unsafe_ptr(), grid_dim=_blocks(fc), block_dim=CSG_TPB)
            var off = _dev_scan(ctx, cnt, fc)
            var total = _dev_word(ctx, off, fc)
            if total == 0:
                _ = off^
                break
            ctx.enqueue_function[bfs_claim_kernel](
                order.unsafe_ptr(), Int32(lo), Int32(fc), arcs.rp.unsafe_ptr(), arcs.adj.unsafe_ptr(), off.unsafe_ptr(),
                Int32(base), claim.unsafe_ptr(), grid_dim=_blocks(fc), block_dim=CSG_TPB)
            ctx.enqueue_function[bfs_won_kernel](
                order.unsafe_ptr(), Int32(lo), Int32(fc), arcs.rp.unsafe_ptr(), arcs.adj.unsafe_ptr(), off.unsafe_ptr(),
                Int32(base), claim.unsafe_ptr(), cnt.unsafe_ptr(), grid_dim=_blocks(fc), block_dim=CSG_TPB)
            var won = _dev_scan(ctx, cnt, fc)
            var met = _dev_word(ctx, won, fc)
            ctx.enqueue_function[bfs_place_kernel](
                order.unsafe_ptr(), Int32(lo), Int32(fc), arcs.rp.unsafe_ptr(), arcs.adj.unsafe_ptr(), off.unsafe_ptr(),
                Int32(base), claim.unsafe_ptr(), won.unsafe_ptr(), pred.unsafe_ptr(), grid_dim=_blocks(fc),
                block_dim=CSG_TPB)
            ctx.synchronize()
            _ = off^
            _ = won^
            lo += fc
            fc = met
            base += total
        res.order = transfer_download_list[DType.int32](ctx, order, lo + fc)
        res.pred = transfer_download_list[DType.int32](ctx, pred, n)
        ctx.synchronize()
        _ = first^
        _ = own^
        _ = dg^
        _ = arcs^
        _ = order^
        _ = pred^
        _ = claim^
        _ = cnt^
        return res^


def csg_depth_first(g: CsgGraph, start: Int, directed: Bool) raises -> CsgOrder:
    """`scipy.sparse.csgraph.depth_first_order`: from `start`, always to the first unmet neighbour in stored order, back
    when there is none. Serial by nature (the module note)."""
    var n = g.n
    var res = CsgOrder()
    var rp = List[Int32]()
    var adj = List[Int32]()
    _arcs_on_host(g, directed, rp, adj)
    var met = List[Bool](length=n, fill=False)
    var at = List[Int32](capacity=n)
    for v in range(n):  # the nodes' first arcs
        at.append(rp[v])
    res.pred = List[Int32](length=n, fill=SP_NO_PRED)
    res.order.append(Int32(start))
    met[start] = True
    var path = List[Int32]()
    path.append(Int32(start))
    while len(path) > 0:  # the walk: every arc is looked at once
        var u = Int(path[len(path) - 1])
        if at[u] == rp[u + 1]:
            _ = path.pop()
            continue
        var v = Int(adj[Int(at[u])])
        at[u] += 1
        if not met[v]:
            met[v] = True
            res.order.append(Int32(v))
            res.pred[v] = Int32(u)
            path.append(Int32(v))
    return res^


# ---------------------------------------------------------------- reverse_cuthill_mckee


def csg_reverse_cuthill_mckee(g: CsgGraph, symmetric: Bool) raises -> List[Int32]:
    """`scipy.sparse.csgraph.reverse_cuthill_mckee(graph, symmetric_mode)`: from the lowest-degree unplaced node, level
    by level, each placed node's unplaced neighbours in the order of their degree; the whole order reversed. The
    neighbours are those of A + A^T (`symmetric`: of A as stored), a node's degree counts them, and a stored diagonal
    entry twice, as SciPy counts. A tie takes the lower node (a neighbour: the one stored first). Serial by nature (the
    module note)."""
    var n = g.n
    var rp = List[Int32]()
    var adj = List[Int32]()
    _arcs_on_host(g, symmetric, rp, adj)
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
    var ip = _I32P(unsafe_from_address=g.indptr)
    var ix = _I32P(unsafe_from_address=g.indices)
    var degree = List[Int](capacity=n)
    var most = 0
    for v in range(n):  # the degrees
        var c = Int(ptr[v + 1]) - Int(ptr[v])
        for e in range(Int(ip.unsafe_load(v)), Int(ip.unsafe_load(v + 1))):  # a stored diagonal entry
            if Int(ix.unsafe_load(e)) == v:
                c += 2
                break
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


# ---------------------------------------------------------------- maximum_flow

comptime CSG_FLOW_DINIC = 0
comptime CSG_FLOW_EDMONDS_KARP = 1


struct CsgFlow(Movable):
    """A maximum flow: its value and, over the pattern of A + A^T (columns ascending, no diagonal), the net flow i -> j."""
    var value: Int64
    var indptr: List[Int32]
    var indices: List[Int32]
    var flow: List[Int32]

    def __init__(out self):
        self.value = Int64(0)
        self.indptr = List[Int32]()
        self.indices = List[Int32]()
        self.flow = List[Int32]()


def _flow_levels(n: Int, net: CsgFlow, room: List[Int64], source: Int, sink: Int, mut level: List[Int32],
                 mut parent: List[Int32]) -> Bool:
    """A breadth-first search of the residual graph from `source`: each node's level (-1 unmet) and the entry that met
    it; whether `sink` was met."""
    for v in range(n):
        level[v] = Int32(-1)
    level[source] = Int32(0)
    var queue = List[Int32](capacity=n)
    queue.append(Int32(source))
    var at = 0
    while at < len(queue) and level[sink] < 0:
        var u = Int(queue[at])
        at += 1
        for e in range(Int(net.indptr[u]), Int(net.indptr[u + 1])):
            var v = Int(net.indices[e])
            if level[v] < 0 and room[e] > 0:
                level[v] = level[u] + 1
                parent[v] = Int32(e)
                queue.append(Int32(v))
    return level[sink] >= 0


def csg_maximum_flow(n: Int, rows: List[Int32], cols: List[Int32], caps: List[Int64], source: Int, sink: Int,
                     method: Int) raises -> CsgFlow:
    """`scipy.sparse.csgraph.maximum_flow`: the arcs rows[k] -> cols[k] with whole capacities (several between the same
    nodes add up). CSG_FLOW_EDMONDS_KARP: a shortest augmenting path a search. CSG_FLOW_DINIC: a search gives the levels,
    then paths that climb them one level an arc, each node remembering the arcs it is done with, until none is left. The
    neighbours are taken in ascending order. Serial by nature (the module note)."""
    var net = CsgFlow()
    var m = len(rows)
    # the pattern of A + A^T: both directions of every arc counted, turned over twice (which sorts), repeats merged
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
    net.indptr = List[Int32](length=n + 1, fill=Int32(0))
    for v in range(n):
        for e in range(Int(off[v]), Int(off[v + 1])):
            if e == Int(off[v]) or tail[e] != tail[e - 1]:
                net.indices.append(tail[e])
                cap_back.append(cap_of[e])
            else:
                cap_back[len(cap_back) - 1] += cap_of[e]
        net.indptr[v + 1] = Int32(len(net.indices))
    # each entry's other direction: walking the rows in order meets every column's rows in order
    var size = len(net.indices)
    var back = List[Int32](length=max(size, 1), fill=Int32(0))
    fill = net.indptr.copy()
    for v in range(n):
        for e in range(Int(net.indptr[v]), Int(net.indptr[v + 1])):
            var u = Int(net.indices[e])
            back[Int(fill[u])] = Int32(e)
            fill[u] += 1
    var capacity = List[Int64](capacity=size)
    for e in range(size):  # the capacity of entry e's own direction
        capacity.append(cap_back[Int(back[e])])
    var room = capacity.copy()
    var level = List[Int32](length=n, fill=Int32(-1))
    var parent = List[Int32](length=n, fill=Int32(-1))
    var path = List[Int32](capacity=n)
    while _flow_levels(n, net, room, source, sink, level, parent):  # the searches (serial by nature)
        if method == CSG_FLOW_EDMONDS_KARP:
            var least = Int64(9223372036854775807)
            var v = sink
            while v != source:
                var e = Int(parent[v])
                least = min(least, room[e])
                v = Int(net.indices[Int(back[e])])
            v = sink
            while v != source:
                var e = Int(parent[v])
                room[e] -= least
                room[Int(back[e])] += least
                v = Int(net.indices[Int(back[e])])
            net.value += least
            continue
        var at = net.indptr.copy()
        path.clear()
        var u = source
        while True:  # Dinic's blocking flow: one path at a time, no arc looked at twice in vain
            if u == sink:
                var least = Int64(9223372036854775807)
                for q in range(len(path)):
                    least = min(least, room[Int(path[q])])
                var cut = len(path)
                for q in range(len(path)):
                    var e = Int(path[q])
                    room[e] -= least
                    room[Int(back[e])] += least
                    if room[e] == 0 and q < cut:
                        cut = q
                net.value += least
                # back to the tail of the first full arc
                u = Int(net.indices[Int(back[Int(path[cut])])])
                while len(path) > cut:
                    _ = path.pop()
                continue
            if at[u] < net.indptr[u + 1]:
                var e = Int(at[u])
                var v = Int(net.indices[e])
                if room[e] > 0 and level[v] == level[u] + 1:
                    path.append(Int32(e))
                    u = v
                else:
                    at[u] += 1
                continue
            if len(path) == 0:
                break
            var e = Int(path.pop())
            u = Int(net.indices[Int(back[e])])
            at[u] += 1
    for e in range(size):  # the net flow of each entry's direction
        var f = capacity[e] - room[e]
        if f > Int64(2147483647) or f < Int64(-2147483648):
            raise Error("ValueError: mojolearn maximum_flow: a flow between two nodes passes the range of int32")
        net.flow.append(Int32(f))
    return net^
