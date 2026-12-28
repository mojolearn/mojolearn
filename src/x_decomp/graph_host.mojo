# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""HOST ONLY (the CPU binding): the graph cells of x_decomp/graph_cells.mojo
run row by row on the host, under the address contract of the other
x_decomp host entries (lane hr2-graph-embed, 2026-10-02)."""
from x_decomp.cells import F32Ptr, I32Ptr
from x_decomp.host import HostExec
from x_decomp.graph_cells import (
    knn_select_row,
    knn_dense_row,
    radius_cell,
    radius_geo_cell,
    lle_iw_row,
    rowbest_row,
    members_comp,
    count_comp,
    join_pair,
)
from x_decomp.host import xd_parallel
from x_neighbors.cc_label_bodies import CcLabelPtr, cc_hook_edge, cc_jump_node  # lane w530-t7: the one components body


def host_components(W: F32Ptr, n: Int, comp: F32Ptr) -> Int:
    """The connected components of the dense graph W (W[u, v] nonzero either way: weak) on the CPU column through the
    one min-label body of every components routine (x_neighbors/cc_label_bodies.mojo `cc_hook_edge` /
    `cc_jump_node`, lane w530-t7: the device kernels `xg_hook_kernel` / `xg_jump_kernel`, sparse.csgraph
    .connected_components and the spectral start call it; the serial union-find copy that was here is gone): rounds of
    a hook over the rows (node tasks) then a jump over the nodes until a round lowers nothing, then the roots numbered
    in index order. The fixed point is unique (every node labelled by its component's lowest node), so `comp` is the
    same words as before: components numbered by their lowest node."""
    var lab = List[Int32](length=max(n, 1), fill=Int32(0))
    var lp = CcLabelPtr(unsafe_from_address=Int(lab.unsafe_ptr()))
    var moved = List[Int32](length=max(n, 1), fill=Int32(0))
    var mp = CcLabelPtr(unsafe_from_address=Int(moved.unsafe_ptr()))

    def init(v: Int) {imm lp}:
        lp.unsafe_store(v, Int32(v))

    xd_parallel(init, n, n)

    def hook(u: Int) {imm W, imm lp, imm mp, imm n}:
        var m = Int32(0)
        for v in range(n):  # row u's entries
            if W.unsafe_load(u * n + v) != Float32(0) and cc_hook_edge(lp, u, v):
                m = Int32(1)
        mp.unsafe_store(u, m)

    def jump(v: Int) {imm lp}:
        cc_jump_node(lp, v)

    for _ in range(n + 1):  # driver-loop: over label rounds (each changing round lowers a label)
        xd_parallel(hook, n, n * n)
        xd_parallel(jump, n, 8 * n)
        var changed = False
        for u in range(n):  # the rows' change words (one compare each)
            if moved[u] != Int32(0):
                changed = True
                break
        if not changed:
            break
    var c = 0
    var rank = List[Int](length=max(n, 1), fill=0)
    for v in range(n):  # the roots numbered in index order (a running count: serial by nature)
        if Int(lab[v]) == v:
            rank[v] = c
            c += 1

    def number(v: Int) {imm lp, imm comp, imm rank}:
        comp.unsafe_store(v, Float32(rank[Int(lp.unsafe_load(v))]))

    xd_parallel(number, n, 2 * n)
    _ = len(lab)
    _ = len(moved)
    _ = len(rank)
    return c


def graph_knn_run(pd: F32Ptr, pi: F32Ptr, po: F32Ptr, n: Int, m: Int, nn: Int, ex: Int) raises:
    """`graph_knn_py`'s typed body (p = [n, m, nn, excl])."""
    var excl = ex != 0
    var take = nn + (1 if excl else 0)
    if take > m or m >= 1 << 24:
        raise Error("x_decomp: knn asks for more neighbors than columns")
    var sv = List[Float32](length=max(n * take, 1), fill=Float32(0))
    var si = List[Float32](length=max(n * take, 1), fill=Float32(0))
    var psv = F32Ptr(unsafe_from_address=Int(sv.unsafe_ptr()))
    var psi = F32Ptr(unsafe_from_address=Int(si.unsafe_ptr()))

    def row(i: Int) {imm pd, imm m, imm take, imm excl, imm nn, imm psv, imm psi, imm pi, imm po}:
        knn_select_row(pd, i, m, take, excl, nn, psv, psi, pi, po)

    xd_parallel(row, n, n * m)  # audit w997a: a task writes its own row of each array (this file's loops ran on one core)
    _ = sv^
    _ = si^


def graph_knn_dense_run(pi: F32Ptr, pw: F32Ptr, po: F32Ptr, n: Int, nn: Int) raises:
    """`graph_knn_dense_py`'s typed body; out (n x n) is written whole."""

    def row(i: Int) {imm pi, imm pw, imm n, imm nn, imm po}:
        for t in range(i * n, (i + 1) * n):  # native data loop (one row of the graph)
            po.unsafe_store(t, Float32(0))
        knn_dense_row(i, pi, pw, n, nn, po)

    xd_parallel(row, n, n * n)


def graph_radius_run(pd: F32Ptr, po: F32Ptr, n: Int, r: Float64) raises:
    """`graph_radius_py`'s typed body."""
    var rr = Float32(r)

    def row(i: Int) {imm pd, imm n, imm rr, imm po}:
        for t in range(i * n, (i + 1) * n):  # native data loop (one row of the graph)
            radius_cell(t, pd, n, rr, po)

    xd_parallel(row, n, n * n)


def graph_radius_geo_run(pq: F32Ptr, pd: F32Ptr, pg: F32Ptr, nq: Int, n: Int, r: Float64) raises:
    """`graph_radius_geo_py`'s typed body."""
    var rr = Float32(r)

    def row(i: Int) {imm pq, imm pd, imm n, imm rr, imm pg}:
        for t in range(i * n, (i + 1) * n):  # native data loop (one query's row, each cell folded in ascending j)
            radius_geo_cell(t, pq, pd, n, rr, pg)

    xd_parallel(row, nq, nq * n * n)


def graph_lle_iw_run(pi: F32Ptr, pw: F32Ptr, po: F32Ptr, n: Int, nn: Int) raises:
    """`graph_lle_iw_py`'s typed body."""

    def row(i: Int) {imm pi, imm pw, imm n, imm nn, imm po}:
        for t in range(i * n, (i + 1) * n):  # native data loop (one row of I - W)
            po.unsafe_store(t, Float32(0))
        lle_iw_row(i, pi, pw, n, nn, po)

    xd_parallel(row, n, n * n)


def graph_join_run(pw: F32Ptr, pd: F32Ptr, pc: F32Ptr, n: Int, C: Int) raises:
    """`graph_join_py`'s typed body (p = [n, C]); w (n x n) gains the joining
    edges in place."""
    var rv = List[Float32](length=max(n * C, 1), fill=Float32(0))
    var rj = List[Float32](length=max(n * C, 1), fill=Float32(0))
    var cnt = List[Int32](length=C + 1, fill=Int32(0))
    var start = List[Int32](length=C + 1, fill=Int32(0))
    var mem = List[Int32](length=max(n, 1), fill=Int32(0))
    var prv = F32Ptr(unsafe_from_address=Int(rv.unsafe_ptr()))
    var prj = F32Ptr(unsafe_from_address=Int(rj.unsafe_ptr()))
    var pcnt = I32Ptr(unsafe_from_address=Int(cnt.unsafe_ptr()))
    var pst = I32Ptr(unsafe_from_address=Int(start.unsafe_ptr()))
    var pm = I32Ptr(unsafe_from_address=Int(mem.unsafe_ptr()))
    for i in range(n):
        rowbest_row(i, pd, pc, n, C, prv, prj)
    for b in range(C):
        count_comp(b, pc, n, pcnt)
    var acc = Int32(0)
    for b in range(C + 1):
        pst.unsafe_store(b, acc)
        if b < C:
            acc += pcnt.unsafe_load(b)
    for b in range(C):
        members_comp(b, pc, n, pst, pm)
    for a in range(C):
        for b in range(a + 1, C):
            join_pair(a, b, n, C, pst, pm, prv, prj, pw)
    _ = rv^
    _ = rj^
    _ = cnt^
    _ = start^
    _ = mem^


def graph_dijkstra_run(pw: F32Ptr, pd: F32Ptr, n: Int) raises:
    """`graph_dijkstra_py`'s typed body."""
    var reached = List[Float32](length=max(n, 1), fill=Float32(0))
    var pr = F32Ptr(unsafe_from_address=Int(reached.unsafe_ptr()))
    HostExec.dijkstra_rows(pw, pd, pr, n)
    _ = reached^
