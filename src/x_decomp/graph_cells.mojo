# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The neighbor-graph builds of Isomap and LocallyLinearEmbedding as cells
(lane hr2-graph-embed, 2026-10-02).

Before this lane the Python kit did these steps in Python on the host: the
k smallest of every distance row by `heapq.nsmallest` (10,000 x 10,000
Python key calls at the board's Isomap / LLE shape), the dense kNN /
radius graph and LLE's I - W written one cell at a time, the connected
component walk and the closest-pair joins of `_fix_connected_components`,
and the compressed arcs of the shortest-path rows (a serial n x n scan in
DevExec). Each is now a cell: the GPU binding launches it on device
resident matrices (x_decomp/graph_device.mojo), the host binding runs the
SAME cells in a loop (x_decomp/graph_host.mojo), so the words agree
on every column.

Compares read operands through `ftz` (Metal flushes compare operands), on
every column alike.

  knn_select_row   the `take` smallest of row i of D (m columns), ties to the
                   LOWER column, kept in insertion order; `excl` drops
                   column i; the first nn are written (index as an exact
                   float, the raw distance).
  knn_dense_row    W[i, idx[i, a]] = w[i, a] (GRAPH_TINY for a zero: scipy
                   drops explicit zeros, the edge must stay); W zero first.
  radius_cell      W[i, j] = D[i, j] (GRAPH_TINY for 0) when j != i and
                   D[i, j] <= r, else 0.
  radius_geo_cell  Isomap's radius transform: G[i, c] = the min over training
                   rows j (ascending) with Dq[i, j] <= r of D[j, c] + Dq[i, j]
                   (the kit's `adds` then `min` words); 0 when row i has no
                   such j (the caller refuses that row).
  lle_iw_row       I - W on the kNN lists: IW[i, i] = 1, IW[i, j] = 0 - w.
  components       min-label fixed point (every node labelled by the lowest
                   node of its weak component, W nonzero either way), then
                   the components numbered by their lowest node ascending.
  join             sklearn `_fix_connected_components`: for every pair of
                   components a < b, the closest (i in a, j in b) by D, ties
                   to the lower i then the lower j, gets the edge D[i, j].
"""
from checks.numerics import ftz
from x_decomp.cells import F32Ptr, I32Ptr, add, sub

comptime GRAPH_TINY = Float32(1.0e-10)


@always_inline
def knn_select_row(
    d: F32Ptr, i: Int, m: Int, take: Int, excl: Bool, nn: Int, sv: F32Ptr, si: F32Ptr, idx: F32Ptr, dst: F32Ptr
):
    var base = i * take
    var row = i * m
    var size = 0
    var worst = Float32(0)
    for j in range(m):
        var v = d.unsafe_load(row + j)
        var key = ftz(v)
        if size == take and not (key < worst):
            continue
        var pos = size if size < take else take - 1
        while pos > 0 and key < ftz(sv.unsafe_load(base + pos - 1)):
            sv.unsafe_store(base + pos, sv.unsafe_load(base + pos - 1))
            si.unsafe_store(base + pos, si.unsafe_load(base + pos - 1))
            pos -= 1
        sv.unsafe_store(base + pos, v)
        si.unsafe_store(base + pos, Float32(j))
        if size < take:
            size += 1
        if size == take:
            worst = ftz(sv.unsafe_load(base + take - 1))
    var a = 0
    for t in range(size):
        var j = Int(si.unsafe_load(base + t))
        if excl and j == i:
            continue
        if a < nn:
            idx.unsafe_store(i * nn + a, Float32(j))
            dst.unsafe_store(i * nn + a, sv.unsafe_load(base + t))
            a += 1
    while a < nn:
        idx.unsafe_store(i * nn + a, Float32(-1))
        dst.unsafe_store(i * nn + a, Float32(0))
        a += 1


@always_inline
def knn_dense_row(i: Int, idx: F32Ptr, w: F32Ptr, n: Int, nn: Int, W: F32Ptr):
    for a in range(nn):
        var j = Int(idx.unsafe_load(i * nn + a))
        if j < 0:
            continue
        var v = w.unsafe_load(i * nn + a)
        W.unsafe_store(i * n + j, v if ftz(v) != Float32(0) else GRAPH_TINY)


@always_inline
def radius_cell(t: Int, D: F32Ptr, n: Int, r: Float32, W: F32Ptr):
    var i = t // n
    var j = t - i * n
    var v = D.unsafe_load(t)
    var o = Float32(0)
    if j != i and ftz(v) <= r:
        o = v if ftz(v) != Float32(0) else GRAPH_TINY
    W.unsafe_store(t, o)


@always_inline
def radius_geo_cell(t: Int, Dq: F32Ptr, D: F32Ptr, n: Int, r: Float32, G: F32Ptr):
    var i = t // n
    var c = t - i * n
    var best = Float32(0)
    var found = False
    for j in range(n):
        var q = Dq.unsafe_load(i * n + j)
        if ftz(q) <= r:
            var cand = add(D.unsafe_load(j * n + c), q)
            if not found:
                best = cand
                found = True
            else:
                best = best if best < cand else cand
    G.unsafe_store(t, best)


@always_inline
def lle_iw_row(i: Int, idx: F32Ptr, wb: F32Ptr, n: Int, nn: Int, IW: F32Ptr):
    IW.unsafe_store(i * n + i, Float32(1))
    for a in range(nn):
        var j = Int(idx.unsafe_load(i * nn + a))
        if j < 0:
            continue
        IW.unsafe_store(i * n + j, sub(IW.unsafe_load(i * n + j), wb.unsafe_load(i * nn + a)))


@always_inline
def rowbest_row(i: Int, D: F32Ptr, comp: F32Ptr, n: Int, C: Int, rv: F32Ptr, rj: F32Ptr):
    """Per component b > comp(i): the closest j in b to row i (ties to the
    lower j); rj = -1 when b holds no such j (never for a real component)."""
    var a = Int(comp.unsafe_load(i))
    for b in range(C):
        rv.unsafe_store(i * C + b, Float32(0))
        rj.unsafe_store(i * C + b, Float32(-1))
    for j in range(n):
        var b = Int(comp.unsafe_load(j))
        if b <= a:
            continue
        var v = D.unsafe_load(i * n + j)
        var cur = Int(rj.unsafe_load(i * C + b))
        if cur < 0 or ftz(v) < ftz(rv.unsafe_load(i * C + b)):
            rv.unsafe_store(i * C + b, v)
            rj.unsafe_store(i * C + b, Float32(j))


@always_inline
def members_comp(b: Int, comp: F32Ptr, n: Int, start: I32Ptr, mem: I32Ptr):
    """Component b's nodes ascending at mem[start[b] ..)."""
    var w = Int(start.unsafe_load(b))
    for v in range(n):
        if Int(comp.unsafe_load(v)) == b:
            mem.unsafe_store(w, Int32(v))
            w += 1


@always_inline
def count_comp(b: Int, comp: F32Ptr, n: Int, cnt: I32Ptr):
    var c = 0
    for v in range(n):
        if Int(comp.unsafe_load(v)) == b:
            c += 1
    cnt.unsafe_store(b, Int32(c))


@always_inline
def join_pair(a: Int, b: Int, n: Int, C: Int, start: I32Ptr, mem: I32Ptr, rv: F32Ptr, rj: F32Ptr, W: F32Ptr):
    var bi = -1
    var bj = -1
    var bv = Float32(0)
    for t in range(Int(start.unsafe_load(a)), Int(start.unsafe_load(a + 1))):
        var i = Int(mem.unsafe_load(t))
        var j = Int(rj.unsafe_load(i * C + b))
        if j < 0:
            continue
        var v = rv.unsafe_load(i * C + b)
        if bi < 0 or ftz(v) < ftz(bv):
            bi = i
            bj = j
            bv = v
    if bi < 0:
        return
    var e = bv if ftz(bv) != Float32(0) else GRAPH_TINY
    W.unsafe_store(bi * n + bj, e)
    W.unsafe_store(bj * n + bi, e)


# ---------------------------------------------------------------- THE SHORTEST-PATH ROW (one body)
#
# Lane w530-t7 (2026-12-20; AGENTS.md "One body per operation", "What we compute and is useful, we expose"): ONE
# Dijkstra row for every shortest path this library computes, on every column: Isomap's geodesic rows (the device
# kernel `dijkstra_kernel` of x_decomp/device.mojo and the host rows of `HostExec.dijkstra_rows`, which ran a second
# copy on its own heap in x_decomp/host_graph.mojo, deleted here) and the public `sparse.csgraph.shortest_path`,
# `sparse.csgraph.dijkstra` and `utils.graph.single_source_shortest_path_length` (x_neighbors/csgraph_run.mojo, both
# columns). The arcs (compressed rows: node u's arcs rp[u] .. rp[u + 1] - 1, to adj[e] with weight wt[e]) carry
# their final weights: the undirected rule of DEVIATION 5314 (`undirected_arc_weight`), unweighted's 1 and the
# admission's refusals are applied once per arc when the arcs are built, never per source.
#
# THE TIE RULE (the same on every column, whatever the order of the arcs within a node or of the launch): the node
# settled next is the unsettled reached node of least distance, ties to the LOWER index (a binary heap on (distance,
# index), a total order: the pop sequence depends only on the keys); a relaxation writes `add(best, w)` (the cell's
# flushed add) when the node is unreached or the sum is strictly smaller; a predecessor ties (an equal sum) to the
# LOWER index. Each distance is the exact minimum of sums formed alike (the visiting order cannot reach it: DEVIATION
# 5314), each predecessor the lowest-index node achieving it among the nodes settled before it, and each origin
# (min_only) its predecessor's: none of them depends on the order of the arcs.


@always_inline
def undirected_arc_weight(a: Float32, b: Float32) -> Float32:
    """DEVIATION 5314 (PIN; row 137): an undirected edge weighs the smaller nonzero of W[u, v] and W[v, u], each read
    through `ftz` (0: no edge). Isomap's dense graphs; `sparse.csgraph` gets the same minimum by relaxing both arcs."""
    var x = ftz(a)
    var y = ftz(b)
    var w = x
    if w == Float32(0) or (y != Float32(0) and y < w):
        w = y
    return w


@always_inline
def sp_less(dist: F32Ptr, db: Int, a: Int, b: Int) -> Bool:
    """Heap order: the smaller distance, ties to the LOWER index."""
    var da = dist.unsafe_load(db + a)
    var dv = dist.unsafe_load(db + b)
    return da < dv or (da == dv and a < b)


@always_inline
def sp_up(heap: I32Ptr, pos: I32Ptr, dist: F32Ptr, db: Int, pb: Int, hb: Int, at: Int):
    var k = at
    var x = Int(heap.unsafe_load(hb + k))
    while k > 0:
        var p = (k - 1) // 2
        var y = Int(heap.unsafe_load(hb + p))
        if not sp_less(dist, db, x, y):
            break
        heap.unsafe_store(hb + k, Int32(y))
        pos.unsafe_store(pb + y, Int32(k))
        k = p
    heap.unsafe_store(hb + k, Int32(x))
    pos.unsafe_store(pb + x, Int32(k))


@always_inline
def sp_down(heap: I32Ptr, pos: I32Ptr, dist: F32Ptr, db: Int, pb: Int, hb: Int, size: Int):
    var k = 0
    var x = Int(heap.unsafe_load(hb))
    while True:
        var c = 2 * k + 1
        if c >= size:
            break
        var cy = Int(heap.unsafe_load(hb + c))
        if c + 1 < size:
            var c2 = Int(heap.unsafe_load(hb + c + 1))
            if sp_less(dist, db, c2, cy):
                c = c + 1
                cy = c2
        if not sp_less(dist, db, cy, x):
            break
        heap.unsafe_store(hb + k, Int32(cy))
        pos.unsafe_store(pb + cy, Int32(k))
        k = c
    heap.unsafe_store(hb + k, Int32(x))
    pos.unsafe_store(pb + x, Int32(k))


#: SciPy's "no predecessor" (scipy.sparse.csgraph's NULL_IDX).
comptime SP_NO_PRED = Int32(-9999)


@always_inline
def sp_row[PRED: Bool, LIMIT: Bool](
    rp: I32Ptr, adj: I32Ptr, wt: F32Ptr, dist: F32Ptr, pred: I32Ptr, origin: I32Ptr, heap: I32Ptr, pos: I32Ptr,
    sources: I32Ptr, s0: Int, s_count: Int, db: Int, pb: Int, hb: Int, n: Int, unreached: Float32, limit: Float32,
) -> Int:
    """Shortest paths from a set of sources over the arcs (rp, adj, wt) (module note: THE TIE RULE): the sources are
    sources[s0 .. s0 + s_count - 1], or the one node s0 when s_count is 0 (a repeated source counts once). dist[db ..
    db + n - 1] receives the distances (`unreached` for a node no path reaches); `PRED`: pred[db ..] each node's
    predecessor (SP_NO_PRED for a source and an unreached node) and origin[db ..] the source its path starts from
    (SP_NO_PRED unreached); `LIMIT`: a sum above `limit` relaxes nothing (scipy's `limit`: such a node stays
    unreached). pos[pb .. pb + n - 1] is int scratch (-1 not queued, -2 finished, else the heap slot) and heap[hb ..
    hb + n - 1] the heap. A weight is never negative here (the builders refuse it). Returns the nodes reached."""
    for v in range(n):  # one source set's row (the cell's own row, written once)
        dist.unsafe_store(db + v, unreached)
        pos.unsafe_store(pb + v, Int32(-1))
        comptime if PRED:
            pred.unsafe_store(db + v, SP_NO_PRED)
            origin.unsafe_store(db + v, SP_NO_PRED)
    var size = 0
    var count = s_count if s_count > 0 else 1
    for k in range(count):  # the sources
        var s = s0 if s_count == 0 else Int(sources.unsafe_load(s0 + k))
        if Int(pos.unsafe_load(pb + s)) != -1:
            continue
        dist.unsafe_store(db + s, Float32(0))
        comptime if PRED:
            origin.unsafe_store(db + s, Int32(s))
        heap.unsafe_store(hb + size, Int32(s))
        pos.unsafe_store(pb + s, Int32(size))
        size += 1
        sp_up(heap, pos, dist, db, pb, hb, size - 1)
    var reached = 0
    while size > 0:  # Dijkstra's settle steps (each depends on the one before)
        var u = Int(heap.unsafe_load(hb))
        size -= 1
        pos.unsafe_store(pb + u, Int32(-2))
        if size > 0:
            heap.unsafe_store(hb, heap.unsafe_load(hb + size))
            sp_down(heap, pos, dist, db, pb, hb, size)
        reached += 1
        var best = dist.unsafe_load(db + u)
        for e in range(Int(rp.unsafe_load(u)), Int(rp.unsafe_load(u + 1))):  # u's arcs
            var v = Int(adj.unsafe_load(e))
            var pv = Int(pos.unsafe_load(pb + v))
            if pv == -2:
                continue
            var nd = add(best, wt.unsafe_load(e))
            comptime if LIMIT:
                if not (nd <= limit):
                    continue
            if pv == -1 or nd < dist.unsafe_load(db + v):
                dist.unsafe_store(db + v, nd)
                comptime if PRED:
                    pred.unsafe_store(db + v, Int32(u))
                    origin.unsafe_store(db + v, origin.unsafe_load(db + u))
                if pv == -1:
                    heap.unsafe_store(hb + size, Int32(v))
                    pos.unsafe_store(pb + v, Int32(size))
                    size += 1
                    sp_up(heap, pos, dist, db, pb, hb, size - 1)
                else:
                    sp_up(heap, pos, dist, db, pb, hb, pv)
            else:
                comptime if PRED:
                    if nd == dist.unsafe_load(db + v) and Int32(u) < pred.unsafe_load(db + v):
                        pred.unsafe_store(db + v, Int32(u))
                        origin.unsafe_store(db + v, origin.unsafe_load(db + u))
    return reached


@always_inline
def arc_count_row(u: Int, W: F32Ptr, n: Int, cnt: I32Ptr):
    """The arcs of node u of Isomap's dense graph W (0 = no edge): v != u whose undirected weight (DEVIATION 5314,
    `undirected_arc_weight`) is nonzero."""
    var c = 0
    for v in range(n):
        if v != u and undirected_arc_weight(W.unsafe_load(u * n + v), W.unsafe_load(v * n + u)) != Float32(0):
            c += 1
    cnt.unsafe_store(u, Int32(c))


@always_inline
def arc_fill_row(u: Int, W: F32Ptr, n: Int, rp: I32Ptr, adj: I32Ptr, wt: F32Ptr):
    """`arc_count_row`'s arcs of node u, ascending from rp[u], each with its undirected weight (the rule applied once
    per arc here, never per source)."""
    var e = Int(rp.unsafe_load(u))
    for v in range(n):
        if v == u:
            continue
        var w = undirected_arc_weight(W.unsafe_load(u * n + v), W.unsafe_load(v * n + u))
        if w != Float32(0):
            adj.unsafe_store(e, Int32(v))
            wt.unsafe_store(e, w)
            e += 1
