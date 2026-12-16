# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Seams DEVIATION 5216 (the PageRank step: the product's one body,
x_neighbors/graph_par.mojo `pr_step_csr`, which the host executor and the
device kernel both run), 5217 (the min-label components: the product's
`op_cc_iterate`, x_neighbors/iter_device.mojo on the GPU and the sparse walk
of x_neighbors/cc_sparse.mojo on the host) and 5204 (Louvain's tie to the
smallest community id, lane hr-graph). Check 5205 (the SVGP system) was
removed with the ops it checked (see the TOMBSTONE in main).

    tools/with_identical_mode.sh pixi run mojo run -I . x_neighbors/checks/graph_check.mojo

Pattern as dist_check.mojo."""
from core.identity_trace import IdentityTrace
from x_neighbors.checks.oracles import o_pagerank_step, o_cc_step
from x_neighbors.checks.seam_util import (
    seam_fixture, fa, ia, zf, zi, count_diff_f32, count_diff_i32, require_separates, same,
)
# TOMBSTONE: the dense check-only op_pagerank_step / op_cc_step (device_ops, host_ops) and their items deleted
# 2026-11-23 by lane/verify-gaps; this check now holds the live bodies; recoverable at aecad68fb8.
from x_neighbors.items import FP, IP, _add
from x_neighbors.iter_device import op_cc_iterate
from x_neighbors.iter_host import op_cc_iterate as h_cc_iterate
from x_neighbors.graph_dev import op_louvain, pr_iterate_gpu
from x_neighbors.graph_host import op_louvain as h_louvain, GraphCpu, pr_iterate_cpu
from x_neighbors.graph_par import (
    Lay, LV_MOVE, L_NSLOT, L_G0, L_COMM, L_IC, L_DEG, L_TLO, L_THI, L_PREV, L_FV, L_EK, L_ORD, _is, _fs, _ls,
    pr_step_csr,
)


def _graph(n: Int, seed: UInt64) -> List[Float32]:
    """A symmetric weighted graph with two clusters and a bridge, and ties."""
    var r = seam_fixture(n, n, seed)
    var a = zf(n * n)
    for i in range(n):
        for j in range(i + 1, n):
            var same_side = (i < n // 2) == (j < n // 2)
            var v = abs(r[i * n + j])
            if (same_side and v > Float32(0.3)) or (i == 0 and j == n - 1):
                var wt = Float32(1 + (i * j) % 3)
                a[i * n + j] = wt
                a[j * n + i] = wt
    return a^


def _pr_step_live(
    q: List[Float32], x: List[Float32], p: List[Float32], dw: List[Float32], dang: List[Int32], n: Int,
    alpha: Float32,
) -> List[Float32]:
    """One PageRank step through the product's body (`graph_par.pr_step_csr`):
    Q's column lists (nonzero cells, rows ascending) and the dangling mass
    folded ascending from +0.0, as `pr_drive` stages them."""
    var indptr = zi(n + 1)
    var rows = List[Int32]()
    var vals = List[Float32]()
    for t in range(n):
        for i in range(n):
            if q[i * n + t] != Float32(0):
                rows.append(Int32(i))
                vals.append(q[i * n + t])
        indptr[t + 1] = Int32(len(rows))
    if len(rows) == 0:
        rows.append(Int32(0))
        vals.append(Float32(0))
    var dsum = Float32(0)
    for i in range(n):
        if Int(dang[i]) != 0:
            dsum = _add(dsum, x[i])
    var res = zf(n)
    var pi = IP(unsafe_from_address=ia(indptr))
    var pr = IP(unsafe_from_address=ia(rows))
    var pv = FP(unsafe_from_address=fa(vals))
    var px = FP(unsafe_from_address=fa(x))
    var pp = FP(unsafe_from_address=fa(p))
    var pd = FP(unsafe_from_address=fa(dw))
    var po = FP(unsafe_from_address=fa(res))
    for t in range(n):
        pr_step_csr(t, pi, pr, pv, px, pp, pd, dsum, po, alpha)
    _ = indptr^  # read through pi above: keep it alive past the loop (seam_util.fa)
    _ = rows^
    _ = vals^
    return res^


def _first_appearance(lab: List[Int32]) -> Tuple[List[Int32], Int]:
    """The labels renumbered in order of first appearance over the nodes
    (scipy's numbering) and the component count: the oracle of the
    relabel both columns' connected-components operations now run (lane
    vdf-misc2, 2026-11-24)."""
    var n = len(lab)
    var seen = List[Int32](length=max(n, 1), fill=Int32(-1))
    var res = List[Int32](length=n, fill=Int32(0))
    var k = 0
    for i in range(n):
        var l = Int(lab[i])
        if seen[l] < 0:
            seen[l] = Int32(k)
            k += 1
        res[i] = seen[l]
    return (res^, k)


def _cc_fixed_point(a: List[Float32], n: Int, variant: Int) -> List[Int32]:
    """The oracle's min-label rounds (o_cc_step) from the identity labels to
    their fixed point; variant 1 takes the max label instead."""
    var lab = zi(n)
    for i in range(n):
        lab[i] = Int32(i)
    for _ in range(n + 1):  # a label moves at most n times: n + 1 rounds reach the fixed point
        var nxt = o_cc_step(a, lab, n, variant)
        if count_diff_i32(nxt, lab) == 0:
            break
        lab = nxt^
    return lab^


def main() raises:
    var tr = IdentityTrace()
    var n = 26
    var q = seam_fixture(n, n, 41)
    for i in range(len(q)):
        q[i] = abs(q[i]) * Float32(0.01)
    var x = seam_fixture(1, n, 42)
    for i in range(n):
        x[i] = abs(x[i]) + Float32(0.01)
    var p = zf(n)
    for i in range(n):
        p[i] = Float32(1) / Float32(n)
    var dang = zi(n)
    dang[3] = 1
    dang[9] = 1
    var w = o_pagerank_step(q, x, p, p, dang, n, Float32(0.85))
    require_separates("5216 pagerank x@Q fold", count_diff_f32(w, o_pagerank_step(q, x, p, p, dang, n, Float32(0.85), 1)))
    var dv = _pr_step_live(q, x, p, p, dang, n, Float32(0.85))
    same("5216 pagerank_step (graph_par.pr_step_csr)", count_diff_f32(dv, w))
    tr.record_list_f32("x_neighbors.pagerank", dv)
    # networkx's `dangling` weights, apart from the personalization
    var dwt = zf(n)
    for i in range(n):
        dwt[i] = Float32(1 + (i * 7) % 5) / Float32(3 * n)
    var wpd = o_pagerank_step(q, x, p, dwt, dang, n, Float32(0.85))
    require_separates("5216 pagerank dangling weights", count_diff_f32(wpd, o_pagerank_step(q, x, p, dwt, dang, n, Float32(0.85), 2)))
    var ddw = _pr_step_live(q, x, p, dwt, dang, n, Float32(0.85))
    same("5216 pagerank dangling (graph_par.pr_step_csr)", count_diff_f32(ddw, wpd))
    tr.record_list_f32("x_neighbors.pagerank_dangling", ddw)
    _ = dwt^

    # ---- PageRank's device route (graph_par.pr_drive): the column lists and
    # the power iteration on the device == the host column, and a real
    # distribution (sums to ~1, every score positive). Row 5 zeroed: a
    # dangling node. An all-zero or never-written device result fails here.
    var pa = _graph(n, 49)
    for j in range(n):
        pa[5 * n + j] = Float32(0)
    var pcols = List[List[Float32]]()
    var pinfs = List[List[Int32]]()
    for col in range(2):
        var px = zf(n)
        var pp = zf(n)
        var pdw = zf(n)
        for i in range(n):
            px[i] = Float32(1) / Float32(n)
            pp[i] = Float32(1) / Float32(n)
            pdw[i] = Float32(1) / Float32(n)
        var pinf = zi(2)
        if col == 0:
            pr_iterate_gpu(fa(pa), fa(px), fa(pp), fa(pdw), ia(pinf), n, 100, Float64(n) * 1e-6, 0, Float32(0.85))
        else:
            pr_iterate_cpu(fa(pa), fa(px), fa(pp), fa(pdw), ia(pinf), n, 100, Float64(n) * 1e-6, 0, Float32(0.85))
        _ = pp^
        _ = pdw^
        pcols.append(px^)
        pinfs.append(pinf^)
    var psum = Float64(0)
    var pmin = Float32(1)
    for i in range(n):
        psum += Float64(pcols[0][i])
        pmin = min(pmin, pcols[0][i])
    if not (psum > 0.99 and psum < 1.01 and pmin > Float32(0)):
        raise Error("5216 pagerank device iterate: not a distribution (sum " + String(psum) + ", min " + String(pmin) + ")")
    same("5216 pagerank iterate device == host", count_diff_f32(pcols[0], pcols[1]))
    same("5216 pagerank iterate info device == host", count_diff_i32(pinfs[0], pinfs[1]))
    tr.record_list_f32("x_neighbors.pagerank_iterate", pcols[0])
    _ = pa^

    # 5217 through the product's connected components (`op_cc_iterate`):
    # the two-cluster graph with its bridge cut, node 7 isolated and one
    # edge kept in one direction only (weak connectivity), from the identity
    # labels to the fixed point; the oracle's min-label rounds and the
    # max-label representative separate on it.
    var g = _graph(n, 43)
    g[0 * n + (n - 1)] = Float32(0)
    g[(n - 1) * n + 0] = Float32(0)
    for j in range(n):
        g[7 * n + j] = Float32(0)
        g[j * n + 7] = Float32(0)
    g[2 * n + 1] = Float32(0)
    g[1 * n + 2] = Float32(1)
    var wc = _cc_fixed_point(g, n, 0)
    require_separates("5217 min-label representative", count_diff_i32(wc, _cc_fixed_point(g, n, 1)))
    # lane vdf-misc2 (2026-11-24): both operations start from the identity
    # themselves (`lab` is output only: poisoned here) and return the
    # fixed point relabelled in order of first appearance, info[1] = the
    # component count + 1
    var want = _first_appearance(wc)
    var dc = zi(n)
    for i in range(n):
        dc[i] = Int32(-5)
    var dinfo = zi(2)
    op_cc_iterate(fa(g), ia(dc), ia(dinfo), n, 0)
    same("5217 connected components device (iter_device.op_cc_iterate)", count_diff_i32(dc, want[0]))
    same("5217 connected components device count", 0 if Int(dinfo[1]) == want[1] + 1 else 1)
    var hc = zi(n)
    for i in range(n):
        hc[i] = Int32(-5)
    var hinfo = zi(2)
    h_cc_iterate(fa(g), ia(hc), ia(hinfo), n, 0)
    same("5217 connected components host (iter_host.op_cc_iterate)", count_diff_i32(hc, want[0]))
    same("5217 connected components host count", 0 if Int(hinfo[1]) == want[1] + 1 else 1)
    same("5217 connected components device == host", count_diff_i32(dc, hc))
    tr.record_list_i32("x_neighbors.cc", dc)
    _ = dinfo^
    _ = hinfo^

    # ---- 5204: one node with two candidate communities of EQUAL gain (node 0
    # of the path 1 - 0 - 2, singletons) moves to the smaller id, community 1
    var lay = Lay(L_NSLOT)
    for b in range(3):
        lay.i(L_G0 + 4 * b, 4)
        lay.i(L_G0 + 4 * b + 1, 4)
        lay.i(L_G0 + 4 * b + 2, 4)
        lay.f(L_G0 + 4 * b + 3, 4)
    lay.i(L_COMM, 3)
    lay.i(L_IC, 8)
    lay.f(L_DEG, 3)
    # The community totals are the fixed-point int64 words (ff8fb5c112):
    # low and high int32 per community, shift n6 = 0 so a total is its
    # degree exactly; L_PREV is the move's write of the old community.
    lay.i(L_TLO, 3)
    lay.i(L_THI, 3)
    lay.i(L_PREV, 3)
    lay.f(L_FV, 4)
    lay.l(L_EK, 4)
    lay.l(L_ORD, 3)
    var ex = GraphCpu(0)
    var gx = ex.alloc(lay)
    var gip = _is(gx, L_G0)
    var gsrc = _is(gx, L_G0 + 1)
    var gcol = _is(gx, L_G0 + 2)
    var gval = _fs(gx, L_G0 + 3)
    var ips: List[Int32] = [0, 2, 3, 4]
    var srcs: List[Int32] = [0, 0, 1, 2]
    var cols: List[Int32] = [1, 2, 0, 0]
    for k in range(4):
        gip.unsafe_store(k, ips[k])
        gsrc.unsafe_store(k, srcs[k])
        gcol.unsafe_store(k, cols[k])
        gval.unsafe_store(k, Float32(1))
    var degs: List[Float32] = [2, 1, 1]
    for k in range(3):
        _is(gx, L_COMM).unsafe_store(k, Int32(k))
        _fs(gx, L_DEG).unsafe_store(k, degs[k])
        _is(gx, L_TLO).unsafe_store(k, Int32(Int(degs[k])))
        _is(gx, L_THI).unsafe_store(k, Int32(0))
    _fs(gx, L_FV).unsafe_store(0, Float32(2))
    _ls(gx, L_ORD).unsafe_store(0, Int64(0))
    var mq = gx
    mq.n0 = 3
    mq.n1 = 0
    mq.n3 = L_G0
    mq.n6 = 0
    mq.x0 = Float32(1)
    ex.run(LV_MOVE, 1, mq)
    var tie = zi(1)
    tie[0] = _is(gx, L_COMM).unsafe_load(0)
    var want = zi(1)
    want[0] = Int32(1)
    var other = zi(1)
    other[0] = Int32(2)
    require_separates("5204 louvain tie (smallest id vs largest)", count_diff_i32(want, other))
    same("5204 louvain tie to the smallest community", count_diff_i32(tie, want))
    _ = ex^

    # two disconnected 4-cliques: the partition is the two cliques, numbered
    # by their lowest node; the device and the host agree bit for bit
    var nq = 8
    var cl = zf(nq * nq)
    for i in range(nq):
        for j in range(nq):
            if i != j and (i < 4) == (j < 4):
                cl[i * nq + j] = Float32(1)
    var cw = zi(nq)
    for i in range(nq):
        cw[i] = Int32(0 if i < 4 else 1)
    var cdl = zi(nq)
    var cdi = zf(2)
    op_louvain(fa(cl), ia(cdl), fa(cdi), nq, 0, Float32(1), Float32(1e-7))
    same("5204 louvain device two cliques", count_diff_i32(cdl, cw))
    var chl = zi(nq)
    var chi = zf(2)
    h_louvain(fa(cl), ia(chl), fa(chi), nq, 0, Float32(1), Float32(1e-7))
    same("5204 louvain host two cliques", count_diff_i32(chl, cw))
    same("5204 louvain two cliques modularity device == host", count_diff_f32(cdi, chi))
    _ = cl^  # the host call read it: keep it alive past the call (seam_util.fa)

    # a ring of equal weights (every move a tie) and the weighted two-cluster
    # graph: device == host, labels and [modularity, levels]
    var ring = zf(n * n)
    for i in range(n):
        ring[i * n + (i + 1) % n] = Float32(1)
        ring[((i + 1) % n) * n + i] = Float32(1)
    var dl = zi(n)
    var di = zf(2)
    op_louvain(fa(ring), ia(dl), fa(di), n, 0, Float32(1), Float32(1e-7))
    var hl = zi(n)
    var hi = zf(2)
    h_louvain(fa(ring), ia(hl), fa(hi), n, 0, Float32(1), Float32(1e-7))
    same("5204 louvain ring labels device == host", count_diff_i32(dl, hl))
    same("5204 louvain ring info device == host", count_diff_f32(di, hi))
    var wg = _graph(n, 47)
    var wdl = zi(n)
    var wdi = zf(2)
    op_louvain(fa(wg), ia(wdl), fa(wdi), n, 0, Float32(1), Float32(1e-7))
    var whl = zi(n)
    var whi = zf(2)
    h_louvain(fa(wg), ia(whl), fa(whi), n, 0, Float32(1), Float32(1e-7))
    same("5204 louvain weighted labels device == host", count_diff_i32(wdl, whl))
    same("5204 louvain weighted info device == host", count_diff_f32(wdi, whi))
    _ = wg^
    tr.record_list_i32("x_neighbors.louvain", dl)

    # TOMBSTONE: check 5205 (the SVGP system, device op_svgp and host op_svgp
    # against o_svgp) deleted 2026-11-11 by lane/round2-fixes: both ops were
    # deleted as unused in 4e93405d15 (SVGP fits through op_svgp_fit_ff), so
    # what it checked no longer exists. Recoverable at 4e93405d15^.
    _ = q^
    _ = x^
    _ = p^
    _ = dang^
    _ = g^
    _ = ring^
    print("PASS x_neighbors graph_check")
